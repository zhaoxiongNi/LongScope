"""Replay the exact embedding gradient, preserving rank counts and dropout RNG."""

import math
from time import perf_counter

import torch
from torch import distributed as dist
from torch import nn

from .contrastive import (
    cached_embeddings,
    capture_rng,
    distributed_objective,
    replay_microbatch,
    replay_rng,
)


class LanguageEncoder(nn.Module):
    def __init__(self, embedding, visual):
        super().__init__()
        self.backbone, self.visual_cache = embedding.model, visual
        self.pool = embedding._pooling_last

    def forward(self, prepared):
        cpu_batch, plan = prepared
        device = self.backbone.device
        batch = {name: value.to(device) for name, value in cpu_batch.items()}
        if self.visual_cache.plan is not None:
            raise RuntimeError(
                "Overlapping model forwards cannot use one ordered visual plan"
            )
        self.visual_cache.plan = plan
        try:
            result = self.backbone(**batch, use_cache=False)
        finally:
            self.visual_cache.plan = None
        vectors = self.pool(result, batch["attention_mask"])
        return vectors.reshape(1, len(vectors), 2048)


def step_update(engine, prepared, identities, dummy, device, arm):
    started = perf_counter()
    engine.set_gradient_accumulation_boundary(False)
    cached, rng = cached_embeddings(engine, prepared, device)
    torch.cuda.synchronize(device)
    forward_finished = perf_counter()
    objective, dimensions, audit = distributed_objective(
        cached, identities, arm == "with_conflict"
    )
    (gradient,) = torch.autograd.grad(objective, cached)
    local_count, global_count = len(prepared), audit["global_groups"]
    dimension_means = torch.stack([dimensions[d].detach() for d in (2048, 512)]) * (
        local_count / global_count
    )
    dist.all_reduce(dimension_means)
    scalar_finished = perf_counter()
    current = engine.global_steps
    slots = audit["transport_slots_per_rank"]
    for idx in range(slots):
        engine.set_gradient_accumulation_boundary(idx == slots - 1)
        if idx < local_count:
            surrogate = replay_microbatch(
                engine,
                prepared[idx],
                rng[idx],
                device,
                cached[idx : idx + 1].detach(),
                gradient[idx : idx + 1],
            )
        else:
            # The short rank participates in ZeRO's same collectives. This text-only slot has zero objective weight.
            with replay_rng(capture_rng(device), device):
                surrogate = engine(dummy).float().sum() * 0
        engine.backward(surrogate, scale_wrt_gas=False)
    engine.step()
    torch.cuda.synchronize(device)
    grad = engine.get_global_grad_norm()
    if (
        engine.global_steps != current + 1
        or grad is None
        or not math.isfinite(float(grad))
        or not float(grad) > 0
    ):
        raise RuntimeError("ZeRO did not apply one finite nonzero global LoRA update")
    return {
        **audit,
        "real_groups": global_count,
        "transport_zero_slots": slots * 2 - global_count,
        "loss2048": dimension_means[0].item(),
        "loss512": dimension_means[1].item(),
        "grad_norm": float(grad),
        "forward_s": forward_finished - started,
        "denominator_s": scalar_finished - forward_finished,
        "replay_optimize_s": perf_counter() - scalar_finished,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
    }
