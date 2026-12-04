#!/usr/bin/env python3
"""Stage the SMD Ref2VA 4-step LoRA on an H200 node (2026-12-04): download smd_lora.safetensors from
zjwfufu/SMD-MiniMax-H3-Ref2VA-4step at the pinned revision into the node's Ref2VA checkpoint root, next to the 8-step
one, and check its size and SHA-256 against the adapter profile (the Hub's LFS hash). transformer_ref and the linked
MiniMax-H3 components are the 8-step deployment's (stage_ref2va_node.py, 2026-11-28): the same base revision.
Run on the node, in the allocation, with the worker venv:  srun --jobid <job> --overlap ... python -I stage_smd4_lora.py
"""
import hashlib
import json
import socket
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path("/var/tmp/jeff-sol-h3/sol-h3-checkpoints-ref2va")
REPO, NAME, REVISION = "zjwfufu/SMD-MiniMax-H3-Ref2VA-4step", "smd_lora.safetensors", "79cee597c038a3d2f19b5cfe8667a068cca82b25"
BYTES, SHA256 = 1383677792, "b8cd339e167ab29e112d4f8934d3ac7f20b7e3269895fb149761bd959336bdd7"


def main():
    started = time.time()
    if not (ROOT / "MiniMax-H3" / "transformer_ref" / "config.json").exists():
        raise FileNotFoundError(f"no prepared Ref2VA root at {ROOT}")
    path = Path(hf_hub_download(REPO, NAME, revision=REVISION, local_dir=ROOT / "SMD-MiniMax-H3-Ref2VA-4step"))
    size = path.stat().st_size
    if size != BYTES:
        raise ValueError(f"{path}: {size} bytes, expected {BYTES}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"{path}: SHA-256 {digest.hexdigest()}, expected {SHA256}")
    print(json.dumps({"node": socket.gethostname(), "path": str(path), "bytes": size, "sha256": digest.hexdigest(),
                      "revision": REVISION, "seconds": round(time.time() - started)}), flush=True)
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
