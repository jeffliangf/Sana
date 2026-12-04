"""Shared paths and helpers for the 12-04 Ref2VA study: SMD Ref2VA 4-step vs 8-step, both with sol_bsa attention on the
same 12 H200 workers (eval 200, seed 42, the exact requests of the 12-03 sol_bsa vs dense study)."""
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROWS_PATH = Path("/home/jeff/verl/data/ref2va_mixed_eval_200_cir.jsonl")
BO4_ROWS_PATH = Path("/home/jeff/verl/data/ref2va_mixed_eval_200_cir_r11.jsonl")  # R1.1 best-of-4 picks for all 200
DENSE_JOBS = Path("/home/jeff/sol-h3-ref2va/gateway/jobs")  # GMI H100 Ref2VA gateway records (the dense renders)
REQUESTS = STUDY / "requests"
RENDERS = STUDY / "renders"
VIDEOS = STUDY / "videos"
SEED = 42
BASE_STUDY = Path("/home/jeff/rl-benchmarks/ref2va-solbsa-vs-dense-20261203")  # the 8-step sol_bsa renders (12-03)
BASE_ARM = "sol_bsa_s42"
ARM = "smd4_sol_bsa_s42"
PROFILE, FORWARDS = "smd-ref2va-4step", 4


def rows(path=None):
    return [json.loads(line) for line in open(path or ROWS_PATH, encoding="utf-8")]


def half(row):
    return {"aa_video_editing": "edit", "pai_r2v_seedance20": "pai"}[row["source"]]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode("utf-8"))


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def save_json(path, value):
    write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def sniff(data):
    """The original clients' MIME rule (data/*_smd_h3_cir/common.py): images need image/*, the worker reads video and
    audio from their bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("unrecognised image bytes")


def base_state(row_id):
    """The 12-03 8-step sol_bsa render record of a row: same request and seed, same nodes, release 0ecc04708fcc."""
    return load_json(BASE_STUDY / "renders" / BASE_ARM / f"{row_id}.json") or {}


def body(request):
    """The POST body of one exact request (requests/s42.jsonl entry), built as the original render.py body_for."""
    conditions = []
    for cond in request["conditions"]:
        data = Path(cond["path"]).read_bytes()
        assert sha_bytes(data) == cond["sha256"], cond["path"]
        mime = sniff(data) if cond["type"] == "image" else "application/octet-stream"
        conditions.append({"type": cond["type"], "role": cond["role"],
                           "uri": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")})
    return {"task": request["task"], "prompt": request["prompt"], "seed": request["seed"],
            "target": request["target_sent"], "conditions": conditions}
