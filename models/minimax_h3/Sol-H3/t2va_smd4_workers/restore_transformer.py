"""Restore MiniMax-H3/transformer (the T2V/I2V base DiT, 61.7 GiB) into this node's T2V checkpoint root.

The 11-28 Ref2VA rollout (deployment/unified-ref2va-20261128) deleted the then-unused T2V transformer from every
fleet node to free /var/tmp. This copies it back from the shared staging on /home (MooseFS): the 14 shards are checked
against staging/manifest.json (size and SHA-256), config.json and the shard index against pinned SHA-256 (the same
bytes as guian's shared MiniMax-H3 that songyang's SMD-E service loads). The hash is computed while copying.

12-04 18:12Z: six nodes x 8 threads all starting on shards 1-6 got EIO from MooseFS (every chunk had 2 healthy
copies: overload, not damage). So: 3 threads per node, each node starting at a different file (job id mod 16, the
14 shards plus config.json and the index), plain 16 MiB reads with up to 8 retries of a failed block (re-opened,
growing pause), and up to 3 attempts per file.
Copies go to transformer.partial-<job> and are renamed only after every file verifies; earlier partial copies are
removed first. Does nothing if transformer/config.json already exists.
    python3 restore_transformer.py <local checkpoint root> <staging dir> <job id>
"""
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PINNED = {"config.json": "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae",
          "diffusion_pytorch_model.safetensors.index.json":
              "ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e"}
PREFIX = "sol-h3-checkpoints/MiniMax-H3/transformer/"
BLOCK = 16 * 2**20


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def read_block(path, offset, size):
    for attempt in range(1, 9):
        try:
            with open(path, "rb", buffering=0) as source:
                source.seek(offset)
                return source.read(size)
        except OSError as error:
            log(f"read retry {attempt} {path.name} @{offset}: {error!r}")
            time.sleep(5 * attempt)
    raise OSError(f"{path}: block at {offset} unreadable after 8 tries")


def copy_once(source, target, want):
    digest, offset = hashlib.sha256(), 0
    size = source.stat().st_size
    with open(target, "wb") as out:
        while offset < size:
            data = read_block(source, offset, min(BLOCK, size - offset))
            if not data:
                raise OSError(f"{source}: short read at {offset}")
            digest.update(data)
            out.write(data)
            offset += len(data)
        out.flush()
        os.fsync(out.fileno())
    if want["bytes"] is not None and size != want["bytes"]:
        raise ValueError(f"{source.name}: {size} bytes, manifest says {want['bytes']}")
    if digest.hexdigest() != want["sha256"]:
        raise ValueError(f"{source.name}: sha256 differs from the manifest")


def main():
    root, staging, job = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    final = root / "MiniMax-H3/transformer"
    if (final / "config.json").exists():
        log("TRANSFORMER_PRESENT")
        return
    assert not final.exists(), f"{final} exists without config.json; inspect it by hand"
    for stale in (root / "MiniMax-H3").glob("transformer.partial-*"):
        log("removing earlier partial copy", stale.name)
        shutil.rmtree(stale)
    manifest = json.loads((staging / "manifest.json").read_text())
    expected = {k[len(PREFIX):]: v for k, v in manifest.items() if k.startswith(PREFIX)}
    assert len(expected) == 14, len(expected)
    expected.update({name: {"sha256": digest, "bytes": None} for name, digest in PINNED.items()})
    source = staging / "sol-h3-checkpoints/MiniMax-H3/transformer"
    assert sorted(p.name for p in source.iterdir()) == sorted(expected), "staged transformer files differ"
    tmp = root / f"MiniMax-H3/transformer.partial-{job}"
    tmp.mkdir(parents=True)
    names = sorted(expected)
    shift = int(job) % len(names)
    names = names[shift:] + names[:shift]

    def copy(name):
        for attempt in range(1, 4):
            try:
                copy_once(source / name, tmp / name, expected[name])
                log("verified", name)
                return name
            except (OSError, ValueError) as error:
                log(f"file retry {attempt} {name}: {error!r}")
                time.sleep(15 * attempt)
        raise RuntimeError(f"{name}: copy failed 3 times")

    started = time.time()
    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(copy, names))
    tmp.rename(final)
    log("TRANSFORMER_RESTORED_VERIFIED", len(done), f"{(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
