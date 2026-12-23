"""Train on two GPUs. Each update uses eight query/positive/negative triples."""

import argparse
import json
import os
from pathlib import Path


def load_pairs(path, videos):
    from .video import bounds

    rows = json.loads(path.read_bytes())
    if not rows or len(rows) % 8:
        raise ValueError("Provide a positive multiple of eight pairs")
    for row in rows:
        if row["split"] != "train" or not row["query"].strip():
            raise ValueError("Expected labeled training queries")
        for role in ("positive", "negative"):
            key, start, end = row[role]
            bounds(start, end, videos[key][1])
        if row["positive"] == row["negative"]:
            raise ValueError("Identical positive and negative")
    return rows


def train(args, rank):
    import torch
    import torch.distributed as dist
    from torch.nn.functional import softplus

    from .reranker import Reranker
    from .snapshot import snapshot_id
    from .video import catalog, digest, sample

    videos = catalog(args.catalog)
    rows = load_pairs(args.pairs, videos)
    signature = {
        "model": snapshot_id(args.model),
        "pairs": digest(args.pairs),
        "catalog": digest(args.catalog),
        "total_steps": len(rows) * 2 // 8,
    }
    torch.manual_seed(188)
    model = Reranker(args.model, train=True)
    params = list(model.params.values())
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    start = 0
    if args.output.exists():
        state = torch.load(args.output, map_location="cpu", weights_only=True)
        if any(state[k] != v for k, v in signature.items()):
            raise ValueError("Model or training data changed since checkpoint")
        model.restore(state["params"])
        opt.load_state_dict(state["opt"])
        start = state["steps"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    for p in params:
        dist.broadcast(p.detach(), 0)
    generator = torch.Generator().manual_seed(188)
    order = [
        idx
        for _ in range(2)
        for idx in torch.randperm(len(rows), generator=generator).tolist()
    ]

    def clip(spec):
        key, a, b = spec
        return sample(videos[key][0], a, b), b - a

    for step in range(start, signature["total_steps"]):
        opt.zero_grad(set_to_none=True)
        for j in range(4):
            row = rows[order[step * 8 + 2 * j + rank]]
            y = model.score(row["query"], [clip(row["positive"])])[0]
            z = model.score(row["query"], [clip(row["negative"])])[0]
            loss = softplus(z - y) + 0.25 * (softplus(-y) + softplus(z))
            (loss / 4).backward()
        # Gradients remain local for four pairs. Average replicas exactly once.
        grad = torch.cat([p.grad.flatten() for p in params])
        dist.all_reduce(grad)
        grad.div_(2)
        for p, g in zip(params, grad.split([p.numel() for p in params]), strict=True):
            p.grad.copy_(g.view_as(p))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 0 or (step + 1) % 12 == 0 or step + 1 == signature["total_steps"]:
            local = torch.cat([p.detach().flatten() for p in params])
            ref = local.clone()
            dist.broadcast(ref, 0)
            if not torch.equal(ref, local) or not torch.isfinite(local).all():
                raise RuntimeError("Non-finite weights or divergent replicas")
            if rank == 0:
                payload = dict(
                    **signature,
                    steps=step + 1,
                    opt=opt.state_dict(),
                    params={k: p.detach().cpu() for k, p in model.params.items()},
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                )
                tmp = args.output.with_name(args.output.name + ".part")
                torch.save(payload, tmp)
                os.replace(tmp, args.output)
                print(
                    json.dumps({"step": step + 1, "grad_norm": norm.item()}), flush=True
                )
            dist.barrier()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "catalog", "pairs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    import torch
    import torch.distributed as dist

    if (
        int(os.environ["WORLD_SIZE"]) != 2
        or os.environ["LOCAL_RANK"] != os.environ["RANK"]
    ):
        cli.error("Run torchrun with two local processes")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        train(args, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
