"""Exact cross-rank MRL objective and bounded activation replay for tied retrieval encoders."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F

from .losses import mrl_infonce


def epoch_batches(count, seed, epoch, batch_size=64):
    """Expose each ordered training group once, with no remote-rank duplicate padding."""
    if (
        type(batch_size) is not int
        or not 32 <= batch_size <= 64
        or count < 32
        or epoch < 0
    ):
        raise ValueError("Expected the frozen range of contrastive group counts")
    order = torch.randperm(
        count, generator=torch.Generator().manual_seed(seed + epoch)
    ).tolist()
    batches = [order[i : i + batch_size] for i in range(0, count, batch_size)]
    if len(batches[-1]) < 32:
        tail = batches.pop()
        if not batches:
            raise ValueError(
                "Cannot preserve both total exposure and minimum batch size"
            )
        previous = batches.pop()
        union = previous + tail
        if len(union) < 64:
            raise ValueError(
                "Choose a full batch size which can support an exact nonpadding tail"
            )
        split = len(union) // 2
        batches.extend((union[:split], union[split:]))
    return batches


def rank_rows(batch, world, rank):
    if world != 2 or rank not in range(world):
        raise ValueError("Expected the qualified dual-rank schedule")
    start, stop = len(batch) * rank // world, len(batch) * (rank + 1) // world
    return batch[start:stop]


def positive_mask(local, ordered, offset, device):
    """Mask false negatives that share a reviewed task, source event, or original."""
    if (
        not 0 <= offset <= len(ordered) - len(local)
        or ordered[offset : offset + len(local)] != local
    ):
        raise ValueError("Global rank order did not preserve local positive alignment")
    if any(
        len(row) != 3 or any(not isinstance(value, str) or not value for value in row)
        for row in ordered
    ):
        raise ValueError("Missing task, event, or original provenance")
    target = torch.arange(offset, offset + len(local), dtype=torch.long, device=device)
    mask = torch.tensor(
        [
            [
                not any(a == b for a, b in zip(query, candidate, strict=True))
                for candidate in ordered
            ]
            for query in local
        ],
        dtype=torch.bool,
        device=device,
    )
    mask.scatter_(1, target.unsqueeze(1), True)
    return target, mask


def local_objective(
    vectors, ids, ordered_positives, ordered_ids, offset, include_conflict
):
    target, mask = positive_mask(ids, ordered_ids, offset, vectors.device)
    total, per_dimension = mrl_infonce(
        vectors[:, 0],
        ordered_positives,
        vectors[:, 2:],
        target,
        mask,
        include_conflict=include_conflict,
    )
    explicit = 3 if include_conflict else 2
    counts = mask.sum(dim=1).tolist()
    return (
        total,
        per_dimension,
        {
            "global_groups": len(ordered_ids),
            "rank_groups": len(ids),
            "in_batch_candidate_counts": counts,
            "explicit_per_query": explicit,
            "denominator_counts": [count + explicit for count in counts],
            "negative_counts": [count - 1 + explicit for count in counts],
        },
    )


def distributed_objective(vectors, ids, include_conflict, *, group=None):
    """Use true global positives and their remote gradients. Pad transport only."""
    if vectors.shape != (len(ids), 5, 2048) or not len(ids):
        raise ValueError(
            "Every real training group must provide query plus four candidate embeddings"
        )
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    if world != 2:
        raise ValueError("Expected actual dual-rank training")
    id_lists = [None] * world
    dist.all_gather_object(id_lists, ids, group=group)
    max_rows = max(map(len, id_lists))
    gathered = all_gather(
        F.pad(vectors[:, 1], (0, 0, 0, max_rows - len(ids))), group=group
    )
    positives = torch.cat(
        [chunk[: len(rows)] for chunk, rows in zip(gathered, id_lists, strict=True)]
    )
    all_ids = [item for rows in id_lists for item in rows]
    offset = sum(map(len, id_lists[:rank]))
    total, per_dimension, counts = local_objective(
        vectors, ids, positives, all_ids, offset, include_conflict
    )
    # ZeRO averages replicas, so each rank contributes its true fraction of global queries.
    scaled = total * (len(ids) * world / len(all_ids))
    return (
        scaled,
        per_dimension,
        {
            **counts,
            "rank_group_counts": list(map(len, id_lists)),
            "transport_slots_per_rank": max_rows,
        },
    )


@dataclass(frozen=True)
class TorchRNG:
    cpu: torch.Tensor
    gpu: torch.Tensor | None


def capture_rng(device):
    return TorchRNG(
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


@contextmanager
def replay_rng(state, device):
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=cuda_devices):
        torch.set_rng_state(state.cpu)
        if state.gpu is not None:
            torch.cuda.set_rng_state(state.gpu, device)
        yield


def cached_embeddings(forward, microbatches, device):
    states, vectors = [], []
    with torch.no_grad():
        for batch in microbatches:
            states.append(capture_rng(device))
            vectors.append(forward(batch))
    return torch.cat(vectors).float().requires_grad_(), states


def replay_microbatch(forward, batch, rng, device, expected, gradient):
    """Return a dot-product surrogate with the exact computed global embedding gradient."""
    with replay_rng(rng, device):
        actual = forward(batch).float()
    if not torch.equal(actual.detach(), expected):
        raise RuntimeError(
            "Activation replay changed cached embeddings or RNG behavior"
        )
    return (actual * gradient).sum()
