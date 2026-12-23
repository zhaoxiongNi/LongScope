"""Pairwise training and online reranking.

Required snapshot: Qwen/Qwen2.5-VL-7B-Instruct.
"""

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from .snapshot import snapshot_id


class Reranker:
    def __init__(self, folder, *, train=False, adapter=None):
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        tokens = [
            self.tokenizer.encode(s, add_special_tokens=False) for s in ("Yes", "No")
        ]
        if any(len(t) != 1 for t in tokens):
            raise ValueError("Expected one-token Yes and No")
        self.labels = [t[0] for t in tokens]
        self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": torch.cuda.current_device()},
        )
        self.net.requires_grad_(False)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda")
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda")
        if train or adapter:
            names = [
                n
                for n, _ in self.net.named_modules()
                if ".language_model.layers." in n
                and n.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj"))
            ]
            if len(names) != 112:
                raise ValueError("Expected 28 layers of Qwen2.5-VL-7B attention")
            config = LoraConfig(
                target_modules=names, r=16, lora_alpha=32, lora_dropout=0.0, bias="none"
            )
            self.net = get_peft_model(self.net, config)
            self.params = {
                k: p for k, p in self.net.named_parameters() if p.requires_grad
            }
            if len(self.params) != 224 or any(
                "lora_" not in k or v.dtype != torch.float32
                for k, v in self.params.items()
            ):
                raise RuntimeError("Expected FP32 language-only LoRA parameters")
            if adapter:
                state = torch.load(adapter, map_location="cpu", weights_only=True)
                if (
                    state["model"] != snapshot_id(folder)
                    or state["steps"] != state["total_steps"]
                ):
                    raise ValueError("Incompatible or incomplete checkpoint")
                self.restore(state["params"])
        if train:
            self.net.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.net.train(train)

    @torch.no_grad()
    def restore(self, weights):
        if self.params.keys() != weights.keys():
            raise ValueError("Adapter keys do not match the backbone")
        for k, v in self.params.items():
            if v.shape != weights[k].shape or not torch.isfinite(weights[k]).all():
                raise ValueError(f"Invalid adapter tensor {k}")
            v.copy_(weights[k])

    def score(self, query, clips):
        """Each item is (RGB frames [T,168,280,3], seconds). Return differentiable margins."""
        pixels, grids, seconds, tokens = [], [], [], []
        for frames, duration in clips:
            if not 1 <= len(frames) <= 16 or frames.shape[1:] != (168, 280, 3):
                raise ValueError("Unexpected 7B frame shape")
            x = torch.from_numpy(frames).cuda().float() / 255
            if len(x) % 2:
                x = torch.cat((x, x[-1:]))
            x = (x - self.mean) / self.std
            m = len(x) // 2
            pixels.append(
                x.reshape(m, 2, 6, 2, 14, 10, 2, 14, 3)
                .permute(0, 2, 5, 3, 6, 8, 1, 4, 7)
                .reshape(-1, 1176)
            )
            grids.append([m, 12, 20])
            seconds.append(duration / m)
            prompt = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                "<|vision_start|>" + "<|video_pad|>" * (60 * m) + "<|vision_end|>\n"
                "Does this video segment closely match the following event, including its timing? "
                + query
                + " Answer only Yes or No.<|im_end|>\n<|im_start|>assistant\n"
            )
            tokens.append(self.tokenizer.encode(prompt, add_special_tokens=False))
        width = max(map(len, tokens))
        padded = [[self.tokenizer.pad_token_id] * (width - len(t)) + t for t in tokens]
        masks = [[0] * (width - len(t)) + [1] * len(t) for t in tokens]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.net(
                input_ids=torch.tensor(padded, device="cuda"),
                attention_mask=torch.tensor(masks, device="cuda"),
                pixel_values_videos=torch.cat(pixels).bfloat16(),
                video_grid_thw=torch.tensor(grids, device="cuda"),
                second_per_grid_ts=torch.tensor(seconds, device="cuda"),
                use_cache=False,
                logits_to_keep=1,
            ).logits
        yes, no = logits[:, -1, self.labels].float().unbind(dim=-1)
        margins = yes - no
        if not torch.isfinite(margins).all():
            raise FloatingPointError("Non-finite Yes/No logits")
        return margins
