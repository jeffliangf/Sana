"""Build the release for the T2V/I2V renderer rank-consistency study (2026-12-04) on h200-login.

New release = 20261204-ref2va-res512-edf374807804 (the H200 fleet's current release: SMD-E 8-step and the Ref2VA
profiles, opt-in 512 via H3_EXPERIMENTAL_SHORT_EDGES) plus ONE adapter profile, smd-t2va-4step:
zjwfufu/SMD-MiniMax-H3-T2VA-4step at 0600ee38, SMD's 4-step text-to-video student (the 8-step sibling is what SMD-E
post-trains). Only adapter_profiles.json changes. The base manifest is verified first; the new tree gets its own
manifest.sha256 (sorted sha256sum lines), release.json and test-evidence.txt, and is installed read-only as
releases/20261204-t2va-smd4-<12 hex of sha256(manifest.sha256)>. Existing releases are never modified.
    python3 build_release.py
"""
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # loading adapters.py must not add __pycache__ to the release tree
ROOT = Path("/home/jeff/sol-h3-h200/releases")
BASE = ROOT / "20261204-ref2va-res512-edf374807804"
STAGED = Path("/home/jeff/sol-h3-h200/deployment/staging/sol-h3-checkpoints")
NAME = "smd-t2va-4step"
ANCHOR = '    "smd-ref2va-8step": {'
ENTRY = '''    "smd-t2va-4step": {
      "description": "SMD-MiniMax-H3-T2VA-4step: SMD's 4-step student for text-to-video and audio, the 4-step sibling of the 8-step student that SMD-E (smd-e-8step) post-trains for visual diversity; no E post-training exists at 4 steps. Trained for text-to-video; as with smd-e-8step, I2V uses the base model's first-frame conditioning",
      "tasks": ["t2v", "i2v"],
      "file": "SMD-MiniMax-H3-T2VA-4step/smd_lora.safetensors",
      "source": {"repo": "zjwfufu/SMD-MiniMax-H3-T2VA-4step",
                 "path": "smd_lora.safetensors",
                 "revision": "0600ee3892c73174ffded6bfd2268efcbd3afb7c"},
      "bytes": 1383677792,
      "sha256": "c3c9a24d76eaa2a3baf7f2c50d05e89a9d9840ae04a69c4fc96a204b450b20ea",
      "transformer_forwards": 4,
      "video_shift": 12.0,
      "audio_shift": 3.0,
      "final_step_size_scale": 0.5,
      "strength": 1.0,
      "alpha": null,
      "reference": "https://huggingface.co/zjwfufu/SMD-MiniMax-H3-T2VA-4step: sampling.json (4 steps, final_step_size_scale 0.5, shifts 12/3, condition_mode t2va, base 939557dc = 42ed227e weights); lora/adapter_config.json h3_peft_state_dict, rank and alpha 128, the same format as the 8-step release that smd-e-8step replaces"
    },
'''


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(16 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_lines(tree):
    files = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file() or p.is_symlink())
    for rel in files:
        assert not (tree / rel).is_symlink(), f"symlink in release tree: {rel}"
        assert "__pycache__" not in rel and not rel.endswith(".pyc"), rel
    return [f"{sha_file(tree / rel)}  {rel}" for rel in files]


def main():
    base_manifest = (BASE / "manifest.sha256").read_text().splitlines()
    assert manifest_lines(BASE / "Sol-H3") == base_manifest, "base release does not match its manifest"
    tmp = ROOT / f".build-t2va-smd4-{os.getpid()}"
    try:
        build(tmp, base_manifest)
    except BaseException:
        if tmp.exists():  # this run's own partial tree only
            for path in [tmp, *tmp.rglob("*")]:
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
            shutil.rmtree(tmp)
        raise


def build(tmp, base_manifest):
    shutil.copytree(BASE / "Sol-H3", tmp / "Sol-H3")
    for path in [tmp, *tmp.rglob("*")]:
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    profiles = tmp / "Sol-H3/adapter_profiles.json"
    text = profiles.read_text()
    assert text.count(ANCHOR) == 1 and f'"{NAME}"' not in text
    profiles.write_text(text.replace(ANCHOR, ENTRY + ANCHOR))
    json.loads(profiles.read_text())
    spec = importlib.util.spec_from_file_location("adapters", tmp / "Sol-H3/h3_runtime/adapters.py")
    adapters = importlib.util.module_from_spec(spec)
    sys.modules["adapters"] = adapters  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(adapters)
    defaults, loaded = adapters.load_profiles(profiles)
    new = adapters.get_profile(NAME, task="t2v", path=profiles)
    adapters.get_profile(NAME, task="i2v", path=profiles)
    staged_sha = adapters.verify_file(new, STAGED / new.file)
    evidence = {
        "profiles": sorted(loaded), "defaults": defaults, "new_profile": new.summary(),
        "worker_task": new.worker_task, "scheduler_points": new.scheduler_points,
        "raw_sigma_grid": adapters.raw_sigma_grid(new.transformer_forwards, new.final_step_size_scale),
        "video_sigmas": new.sigmas(new.video_shift), "audio_sigmas": new.sigmas(new.audio_shift),
        "staged_file": str(STAGED / new.file), "staged_sha256": staged_sha,
        "smd_e_8step_unchanged": adapters.get_profile("smd-e-8step", path=profiles).summary()
        == adapters.get_profile("smd-e-8step", path=BASE / "Sol-H3/adapter_profiles.json").summary(),
    }
    lines = manifest_lines(tmp / "Sol-H3")
    changed = sorted(set(lines) - set(base_manifest))
    assert len(lines) == len(base_manifest) and [l.split("  ", 1)[1] for l in changed] == ["adapter_profiles.json"], changed
    manifest = "\n".join(lines) + "\n"
    (tmp / "manifest.sha256").write_text(manifest)
    source_sha = hashlib.sha256(manifest.encode()).hexdigest()
    name = f"20261204-t2va-smd4-{source_sha[:12]}"
    final = ROOT / name
    assert not final.exists(), final
    (tmp / "release.json").write_text(json.dumps({
        "release_name": name, "release_dir": str(final / "Sol-H3"), "source_sha256": source_sha,
        "source_sha256_definition": "sha256(manifest.sha256); sorted sha256sum lines for every source file",
        "source_file_count": len(lines), "base_release": str(BASE / "Sol-H3"),
        "changed_files": ["adapter_profiles.json"], "added_profile": NAME,
        "experimental_environment": {"H3_EXPERIMENTAL_SHORT_EDGES": "512,768"}, "default_short_edge": 768,
        "purpose": "T2V/I2V renderer rank-consistency study (arms B: 4-step at 768, D: 4-step at 512)",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n")
    (tmp / "test-evidence.txt").write_text(json.dumps(evidence, indent=2) + "\n")
    tmp.rename(final)
    for path in sorted([final, *final.rglob("*")], key=lambda p: -len(p.parts)):
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"release": str(final / "Sol-H3"), "source_sha256": source_sha, "files": len(lines),
                      "staged_sha256_ok": staged_sha == new.sha256, "smd_e_unchanged": evidence["smd_e_8step_unchanged"],
                      "video_sigmas": evidence["video_sigmas"]}))


if __name__ == "__main__":
    main()
