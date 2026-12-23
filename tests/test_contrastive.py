"""Two real Gloo ranks verify global MRL and activation replay on CPU fixtures."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("Install PyTorch for two-rank gradient checks")

import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch import nn

from longscope.tower.contrastive import (
    cached_embeddings,
    distributed_objective,
    epoch_batches,
    local_objective,
    rank_rows,
    replay_microbatch,
)


def samples(n):
    generator = torch.Generator().manual_seed(77)
    features = torch.randn(n, 5, 9, generator=generator)
    ids = [(f"task-{i // 3}", f"event-{i}", f"orig-{i % 8}") for i in range(n)]
    return features, ids


def model():
    torch.manual_seed(271)
    return nn.Sequential(nn.Dropout(p=0.1), nn.Linear(9, 2048, bias=False))


def worker(rank, rendezvous, report):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", world_size=2, rank=rank
    )
    cpu = torch.device("cpu")
    error_peaks = {}
    for size in (64, 32, 33):
        for conflict in (True, False):
            x, ids = samples(size)
            net = model()
            local = rank_rows(list(range(size)), 2, rank)
            local_ids = [ids[i] for i in local]
            torch.manual_seed(912 + rank)
            random_start = torch.get_rng_state()
            cached, states = cached_embeddings(net, [x[i : i + 1] for i in local], cpu)
            after_cache = torch.get_rng_state()
            loss, _, audit = distributed_objective(cached, local_ids, conflict)
            loss_value = loss.detach().clone()
            dist.all_reduce(loss_value)
            objective = loss_value / 2
            (gradient,) = torch.autograd.grad(loss, cached)
            for i, row in enumerate(local):
                replay_microbatch(
                    net,
                    x[row : row + 1],
                    states[i],
                    cpu,
                    cached[i : i + 1].detach(),
                    gradient[i : i + 1],
                ).backward()
            assert torch.equal(after_cache, torch.get_rng_state())
            observed = net[-1].weight.grad.detach().clone()
            dist.all_reduce(observed)
            observed /= 2
            reference = model()
            all_vectors = []
            for actual_rank in range(2):
                torch.manual_seed(912 + actual_rank)
                if actual_rank == rank:
                    assert torch.equal(torch.get_rng_state(), random_start)
                all_vectors.extend(
                    reference(x[i : i + 1])
                    for i in rank_rows(list(range(size)), 2, actual_rank)
                )
            vectors = torch.cat(all_vectors)
            expected, _, reference_counts = local_objective(
                vectors, ids, vectors[:, 1], ids, 0, conflict
            )
            expected.backward()
            assert audit["denominator_counts"] == [
                reference_counts["denominator_counts"][i] for i in local
            ]
            assert (
                audit["global_groups"] == size
                and sum(audit["rank_group_counts"]) == size
            )
            assert torch.allclose(objective, expected, rtol=2e-6, atol=2e-6), (
                objective,
                expected,
            )
            assert torch.allclose(
                observed, reference[-1].weight.grad, rtol=2e-4, atol=2e-7
            )
            error_peaks[f"groups_{size}_conflict_{conflict}"] = {
                "max_gradient_abs_error": float(
                    (observed - reference[-1].weight.grad).abs().max()
                ),
                "max_loss_abs_error": float((objective - expected).detach().abs()),
                "global_groups": size,
                "rank_group_counts": audit["rank_group_counts"],
                "example_actual_denominator": audit["denominator_counts"][0],
                "transport_slots_per_rank": audit["transport_slots_per_rank"],
            }
    if rank == 0:
        Path(report).write_text(
            json.dumps(error_peaks, sort_keys=True), encoding="utf-8"
        )
    dist.destroy_process_group()


class ContrastiveTests(unittest.TestCase):
    def test_gradient_matches_unsharded(self):
        assert [len(batch) for batch in epoch_batches(5505, 743, 0)] == [64] * 85 + [
            32,
            33,
        ]
        for epoch in range(3):
            ordered = [
                index for batch in epoch_batches(5505, 743, epoch) for index in batch
            ]
            assert sorted(ordered) == list(range(5505))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            mp.spawn(
                worker,
                args=((path / "rendezvous").as_posix(), str(path / "report.json")),
                nprocs=2,
            )
            self.assertEqual(len(json.loads((path / "report.json").read_text())), 6)
