"""Two-rank tied encoder training using DeepSpeed ZeRO-2 and GradCache."""

import argparse
import json
import os
from pathlib import Path

QUERY = "Retrieve a screen recording segment showing the concrete action and resulting state described by the query."
SEED = 743


def make_encoder(folder):
    import torch
    from peft import LoraConfig, get_peft_model

    from ..snapshot import embedding_code

    module = embedding_code(folder)

    class StrictEmbedder(module.Qwen3VLEmbedder):
        def prepare(self, examples):
            conversations = [self.format_model_input(**item) for item in examples]
            text = self.processor.apply_chat_template(
                conversations, add_generation_prompt=True, tokenize=False
            )
            images, packed, kwargs = module.process_vision_info(
                conversations,
                image_patch_size=16,
                return_video_metadata=True,
                return_video_kwargs=True,
            )
            videos, metadata = map(list, zip(*packed)) if packed else (None, None)
            return self.processor(
                text=text,
                images=images,
                videos=videos,
                video_metadata=metadata,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                do_resize=False,
                return_tensors="pt",
                **kwargs,
            )

    encoder = StrictEmbedder(
        model_name_or_path=str(folder),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        max_pixels=640 * 360,
        total_pixels=12 * 640 * 360,
        num_frames=None,
        max_frames=None,
        attn_implementation="flash_attention_2",
    )
    encoder.model.to("cuda")
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    )
    encoder.model = get_peft_model(encoder.model, config)
    encoder.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return encoder


def prepare_one(encoder, folder, row):
    import numpy as np
    from PIL import Image

    from .cache import cpu_video_plan

    if row["split"] != "train":
        raise ValueError("Only training groups can enter the optimizer")
    path = (folder / row["frames"]).resolve(strict=True)
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Frame archive outside the training directory")
    with np.load(path, allow_pickle=False) as arrays:
        pos, fail = arrays["positive"], arrays["failure"]
    if any(
        x.ndim != 4
        or x.shape[-1] != 3
        or x.dtype != np.uint8
        or not len(x)
        or len(x) % 2
        for x in (pos, fail)
    ):
        raise ValueError("Expected non-empty, even RGB uint8 frame sequences")
    if np.array_equal(pos, pos[::-1]):
        raise ValueError("Reversing these frames does not create a negative")
    examples = [{"text": row["query"], "instruction": QUERY}]
    # Conflict pairs the failure pixels with contradictory text.
    for key, rgb in zip(
        ("positive", "reverse", "failure", "conflict"),
        (pos, pos[::-1], fail, fail),
        strict=True,
    ):
        examples.append(
            {"video": [Image.fromarray(frame) for frame in rgb], "text": row[key][:800]}
        )
    batch = encoder.prepare(examples)
    return (batch, cpu_video_plan(batch)), (row["task"], row["event"], row["source"])


def train(args, rank):
    import deepspeed
    import torch
    from torch import distributed as dist

    from ..snapshot import snapshot_id
    from .cache import FrozenVideoFeatures
    from .contrastive import epoch_batches, rank_rows
    from .step import LanguageEncoder, step_update

    rows = json.loads(args.groups.read_bytes())
    schedules = [epoch_batches(len(rows), SEED, epoch) for epoch in range(3)]
    if args.output.exists():
        raise FileExistsError("Use a new output directory for each tower run")
    dist.barrier()
    torch.manual_seed(SEED)
    encoder = make_encoder(args.model)
    adapter = encoder.model
    raw = adapter.get_base_model().model
    cache = FrozenVideoFeatures(raw, snapshot_id(args.model), cache_mib=3072)
    model = LanguageEncoder(encoder, cache)
    model.train()
    cache.visual.eval()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params or any("language_model" not in k or "lora_" not in k for k in params):
        raise RuntimeError("Only language tower LoRA weights may be updated")
    config = {
        "train_batch_size": 64,
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 32,
        "gradient_clipping": 1.0,
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "zero_optimization": {
            "stage": 2,
            "reduce_scatter": True,
            "contiguous_gradients": True,
            "overlap_comm": False,
            "reduce_bucket_size": 10000000,
            "allgather_bucket_size": 10000000,
        },
    }
    optimizer = torch.optim.AdamW(list(params.values()), lr=2e-5)
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        model_parameters=list(params.values()),
        config=config,
        dist_init_required=False,
    )
    cache.visual.eval()
    if engine.zero_optimization_stage() != 2 or not engine.bfloat16_enabled():
        raise RuntimeError("BF16 ZeRO stage 2 is required")
    dummy = (encoder.prepare([{"text": "padding", "instruction": QUERY}]), None)
    samples = 0
    for epoch, batches in enumerate(schedules, 1):
        for batch in batches:
            indices = rank_rows(batch, 2, rank)
            prepared, ids = zip(
                *(prepare_one(encoder, args.groups.parent, rows[i]) for i in indices),
                strict=True,
            )
            stats = step_update(
                engine, prepared, list(ids), dummy, torch.device("cuda", rank), args.arm
            )
            samples += len(batch)
            engine.global_samples = samples
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            epoch=epoch,
                            step=engine.global_steps,
                            samples=samples,
                            **stats,
                        )
                    ),
                    flush=True,
                )
        if rank == 0:
            adapter.save_pretrained(
                args.output / f"epoch-{epoch}", safe_serialization=True
            )
        dist.barrier()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "groups", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument(
        "--arm", choices=("with_conflict", "without_conflict"), default="with_conflict"
    )
    args = cli.parse_args()
    import torch
    from torch import distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or rank != int(os.environ["RANK"]):
        cli.error("Run torchrun with exactly two local ranks")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        train(args, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
