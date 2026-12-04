"""The daily worker disk cleanup (disk_cleanup/cleanup.py): what it deletes, moves and keeps."""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

spec = importlib.util.spec_from_file_location("disk_cleanup", Path(__file__).resolve().parents[1] / "disk_cleanup/cleanup.py")
cleanup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleanup)

OLD = time.time() - 3 * 3600
PORT = "18090"


def job_id(n):
    return f"{n:08x}-0000-4000-8000-000000000000"


def write(path, data, *, old=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    if old:
        os.utime(path, (OLD, OLD))


def add_job(local, n, status="succeeded", *, mp4=b"", inputs=("png",), old=True):
    folder = local / PORT
    write(folder / f"{job_id(n)}.json", {"id": job_id(n), "status": status}, old=old)
    if mp4:
        write(folder / f"{job_id(n)}.mp4", mp4, old=old)
    for index, kind in enumerate(inputs):
        write(folder / f"{job_id(n)}.keyframe{index}.{kind}", b"input %d" % index, old=old)


def archive(gateway, n, video, *, cached=True, status="succeeded", sha=None):
    write(gateway / "jobs" / f"{job_id(n)}.json",
          {"job": {"id": job_id(n), "status": status}, "video_cached": cached,
           **({"video_sha256": sha or hashlib.sha256(video).hexdigest(), "video_bytes": len(video)} if cached else {})})
    if cached:
        write(gateway / "videos" / f"{job_id(n)}.mp4", video)


def snapshot(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


def run(monkeypatch, tmp_path, *extra):
    monkeypatch.setattr(sys, "argv", ["cleanup.py", "--local", str(tmp_path / "local"), "--gateway",
                                      str(tmp_path / "gateway"), "--dest", str(tmp_path / "dest"), *extra])
    return cleanup.main()


def test_daily_cleanup_rules(tmp_path, monkeypatch, capsys):
    local, gateway, dest = tmp_path / "local", tmp_path / "gateway", tmp_path / "dest"
    add_job(local, 1, mp4=b"video 1", inputs=("png", "matroska", "wav"))  # archived duplicate
    archive(gateway, 1, b"video 1")
    add_job(local, 2, mp4=b"video 2")  # the gateway has not archived it yet
    archive(gateway, 2, b"video 2", cached=False, status="succeeded")
    add_job(local, 3, mp4=b"video 3", old=False)  # too recent
    archive(gateway, 3, b"video 3")
    add_job(local, 4, status="running")  # still on the worker
    add_job(local, 5, mp4=b"video 5", inputs=("jpg",))  # a direct job: no gateway record
    add_job(local, 6, mp4=b"video 6")  # the archive copy differs
    archive(gateway, 6, b"video 6", sha="0" * 64)
    add_job(local, 7, status="failed", inputs=("mp4",))  # failed on the worker: inputs only
    add_job(local, 8, inputs=())  # cleaned before: the record alone
    write(local / PORT / "warmup-5s-0.mp4", b"warmup")
    write(local / PORT / "notes.txt", b"not ours")
    before = snapshot(tmp_path)

    assert run(monkeypatch, tmp_path) == 0  # a dry run changes nothing
    assert snapshot(tmp_path) == before
    assert "7 jobs with files, 1 record-only" in capsys.readouterr().out

    manifest = tmp_path / "run" / "manifest.jsonl.gz"
    assert run(monkeypatch, tmp_path, "--apply", "--manifest", str(manifest)) == 0
    out = capsys.readouterr().out
    assert "spot check: 9 files re-checked, 0 problems" in out  # 1 duplicate, 2 moved, 6 inputs
    left = set(snapshot(local / PORT))
    expected_left = {
        f"{job_id(1)}.json",
        *{f"{job_id(2)}{suffix}" for suffix in (".json", ".mp4", ".keyframe0.png")},
        *{f"{job_id(3)}{suffix}" for suffix in (".json", ".mp4", ".keyframe0.png")},
        f"{job_id(4)}.json", f"{job_id(4)}.keyframe0.png",
        f"{job_id(5)}.json", f"{job_id(6)}.json", f"{job_id(7)}.json", f"{job_id(8)}.json",
        "warmup-5s-0.mp4", "notes.txt",
    }
    assert left == expected_left
    host = socket.gethostname().split(".")[0]
    moved = dest / host / PORT
    assert sorted(path.name for path in moved.iterdir()) == sorted(
        [f"{job_id(5)}.json", f"{job_id(5)}.mp4", f"{job_id(6)}.json", f"{job_id(6)}.mp4"])
    assert (moved / f"{job_id(5)}.mp4").read_bytes() == b"video 5"
    gateway_files = [path for path in snapshot(tmp_path) if path.startswith("gateway/")]
    assert gateway_files == [path for path in before if path.startswith("gateway/")]  # never changed
    entries = [json.loads(line) for line in gzip.open(manifest, "rt")]
    actions = sorted((entry["job"][:8], entry["file"].split(".", 1)[1], entry["action"], entry["reason"])
                     for entry in entries)
    assert actions == [
        ("00000001", "keyframe0.png", "delete", "input"),
        ("00000001", "keyframe1.matroska", "delete", "input"),
        ("00000001", "keyframe2.wav", "delete", "input"),
        ("00000001", "mp4", "delete", "archived-identical"),
        ("00000005", "keyframe0.jpg", "delete", "input"),
        ("00000005", "mp4", "move", "direct-job"),
        ("00000006", "keyframe0.png", "delete", "input"),
        ("00000006", "mp4", "move", "archive-mismatch"),
        ("00000007", "keyframe0.mp4", "delete", "input"),
    ]


def test_spot_check_reports_a_bad_archive_copy(tmp_path, monkeypatch, capsys):
    add_job(tmp_path / "local", 1, mp4=b"video 1")
    archive(tmp_path / "gateway", 1, b"video 1")
    real_unlink = os.unlink

    def unlink_and_damage_archive(path, *args, **kwargs):
        real_unlink(path, *args, **kwargs)
        if str(path).endswith(".mp4"):  # the archive copy changes after the duplicate was deleted
            (tmp_path / "gateway" / "videos" / f"{job_id(1)}.mp4").write_bytes(b"damaged")

    monkeypatch.setattr(cleanup.os, "unlink", unlink_and_damage_archive)
    assert run(monkeypatch, tmp_path, "--apply", "--manifest", str(tmp_path / "m.jsonl.gz")) == 1
    assert "SPOT CHECK PROBLEM" in capsys.readouterr().out


def test_missing_output_root_is_a_no_op(tmp_path, monkeypatch, capsys):
    assert run(monkeypatch, tmp_path, "--apply") == 0
    assert "nothing to do" in capsys.readouterr().out
