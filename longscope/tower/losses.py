"""Hard-negative-weighted, multi-negative 2048/512 Matryoshka contrastive loss."""

import math

import torch
import torch.nn.functional as F


def mrl_infonce(
    query,
    positives,
    hard,
    local_target,
    valid,
    *,
    temperature=0.05,
    hard_weight=2.0,
    include_conflict=True,
):
    if (
        query.ndim != 2
        or positives.ndim != 2
        or query.shape[-1] != 2048
        or positives.shape[-1] != 2048
    ):
        raise ValueError("Expected unnormalized native 2048-dimensional embeddings")
    if hard.shape != (len(query), 3, 2048) or valid.shape != (
        len(query),
        len(positives),
    ):
        raise ValueError(
            "Expected three explicit negatives per query and a mask over batch positives"
        )
    output = {}
    for dim in (2048, 512):
        q = F.normalize(query[:, :dim].float(), dim=-1)
        p = F.normalize(positives[:, :dim].float(), dim=-1)
        n = F.normalize(hard[:, :, :dim].float(), dim=-1)
        batch_logits = (q @ p.T / temperature).masked_fill(~valid, -torch.inf)
        hard_logits = torch.einsum("qd,qkd->qk", q, n) / temperature + math.log(
            hard_weight
        )
        if not include_conflict:
            keep = torch.tensor(
                [True, True, False], dtype=torch.bool, device=hard_logits.device
            )
            hard_logits = hard_logits.masked_fill(~keep, -torch.inf)
        logits = torch.cat((batch_logits, hard_logits), dim=-1)
        output[dim] = F.cross_entropy(logits, local_target)
    return (output[2048] + output[512]) * 0.5, output
