#!/usr/bin/env python3
"""Stage the SMD Ref2VA checkpoint root on an H200 node (2026-11-28): download transformer_ref (MiniMax-H3 at the
revision the node's T2V copy has) and the pinned SMD Ref2VA LoRA from Hugging Face, verify both against the GMI
staging manifest (HF tree API hashes), and link the shared MiniMax-H3 components, as stage_node.py does on GMI.
Run on the node with the worker venv:  /var/tmp/jeff-sol-h3/sol-h3-venv/bin/python -I stage_ref2va_node.py <manifest>
"""
import hashlib, json, os, socket, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

LOCAL = Path("/var/tmp/jeff-sol-h3")
SHARED = LOCAL / "sol-h3-checkpoints" / "MiniMax-H3"
ROOT = LOCAL / "sol-h3-checkpoints-ref2va"
LINKED = ("audio_scheduler", "audio_vae", "model_index.json", "modular_model_index.json", "processor", "scheduler",
          "text_encoder", "tokenizer", "vae")
LORA = ("zjwfufu/SMD-MiniMax-H3-Ref2VA-8step", "smd_lora.safetensors", "43c63243aeac06216e1bfb2143c21b0e1679090f")


def check(path, expected):
    size = path.stat().st_size
    if size != expected["bytes"]:
        raise ValueError(f"{path}: {size} bytes, expected {expected['bytes']}")
    if "sha256" in expected:
        value, want = hashlib.sha256(), expected["sha256"]
    else:
        value, want = hashlib.sha1(b"blob %d\0" % size), expected["git_blob_sha1"]
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 2**20), b""):
            value.update(chunk)
    if value.hexdigest() != want:
        raise ValueError(f"{path}: digest {value.hexdigest()} != {want}")
    return path.name


def main():
    started = time.time()
    manifest = json.loads(Path(sys.argv[1]).read_text())
    files, revision = manifest["files"], manifest["model_revision"]
    model = ROOT / "MiniMax-H3"
    model.mkdir(parents=True, exist_ok=True)
    for name in LINKED:
        target, link = SHARED / name, model / name
        if not target.exists():
            raise FileNotFoundError(f"cached T2V component missing: {target}")
        if not (link.is_symlink() and os.readlink(link) == str(target)):
            if link.exists() or link.is_symlink():
                raise FileExistsError(f"unexpected existing entry: {link}")
            link.symlink_to(target)
    snapshot_download("MiniMaxAI/MiniMax-H3", revision=revision, allow_patterns=["transformer_ref/*"],
                      local_dir=model, max_workers=8)
    print(f"downloaded transformer_ref in {time.time() - started:.0f} s", flush=True)
    repo, name, lora_revision = LORA
    hf_hub_download(repo, name, revision=lora_revision, local_dir=ROOT / "SMD-MiniMax-H3-Ref2VA-8step")
    checks = [(ROOT / "MiniMax-H3" / key, value) for key, value in files.items() if key.startswith("transformer_ref/")]
    checks += [(ROOT / key, value) for key, value in files.items() if not key.startswith("transformer_ref/")]
    on_disk = {p.relative_to(model / "transformer_ref").as_posix() for p in (model / "transformer_ref").rglob("*")
               if p.is_file()}
    expected = {key.split("/", 1)[1] for key in files if key.startswith("transformer_ref/")}
    if on_disk != expected:
        raise ValueError(f"transformer_ref files differ from the manifest: extra {sorted(on_disk - expected)}, "
                         f"missing {sorted(expected - on_disk)}")
    with ThreadPoolExecutor(8) as pool:
        verified = list(pool.map(lambda item: check(*item), checks))
    print(json.dumps({"node": socket.gethostname(), "root": str(ROOT), "revision": revision,
                      "lora_revision": lora_revision, "verified_files": len(verified),
                      "seconds": round(time.time() - started)}), flush=True)
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
