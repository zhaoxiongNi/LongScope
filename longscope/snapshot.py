"""Shared loader for reviewed, local Qwen3-VL embedding snapshots."""

import hashlib
import importlib.util


def snapshot_id(folder):
    h = hashlib.sha256()
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise ValueError("Local model snapshot is missing safetensors weights")
    files += sorted(folder.glob("*.json")) + sorted((folder / "scripts").glob("*.py"))
    for p in files:
        with p.open("rb") as stream:
            h.update(p.name.encode())
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def embedding_code(folder):
    path = folder / "scripts" / "qwen3_vl_embedding.py"
    spec = importlib.util.spec_from_file_location("official_qwen_embedding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
