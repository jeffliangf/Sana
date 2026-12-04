#!/usr/bin/env python3
"""Free H3 worker disk space on this node without losing a video that exists only here.

Runs on a GPU node, normally from run.sh once a day (approved by the deployment owner on 2026-12-03). Standard
library only, so the node's system python3 runs it.

Scope: <local>/<port>/ files named <job-id>.mp4, <job-id>.json and <job-id>.keyframe<N>.<ext> (a request's uploaded
inputs: keyframes and Ref2VA reference images, videos and audio). warmup-*.mp4 and every other file are never touched.
A job is handled only when its worker record is settled (succeeded/failed) and all its files are older than
--min-age-hours.

  <id>.mp4        gateway record has video_cached, and this copy's SHA-256 and size equal the
                  record's video_sha256/video_bytes and the archive file's size  -> delete (duplicate)
                  gateway job still pending                                     -> keep (whole job)
                  anything else (direct job, gateway job failed, archive copy
                  missing or different)                                         -> move, plus a copy of <id>.json
  <id>.keyframe*  uploaded inputs, needed only while the job runs: the caller
                  has them and the job records keep their SHA-256              -> delete
  <id>.json       the worker's record (job status, idempotency)                 -> keep

Until 2026-12-03 the inputs were moved to <dest> like worker-only videos; the owner chose to delete them instead.

"Move" copies to <dest>/<host>/<port>/<name>.partial, fsyncs, re-reads and compares SHA-256, renames, and only then
deletes the local file. Without --apply nothing changes, but the plan is fully computed. With --apply every delete
and move goes to --manifest (gzipped JSON lines), and a spot check follows: archive copies of deleted duplicates are
re-hashed, moved copies are re-hashed, and deleted files must be gone. Exit 1 on any error or spot-check problem.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

LOCAL = "/var/tmp/jeff-sol-h3/sol-h3-service"
GATEWAY = "/home/jeff/sol-h3-h200/gateway"
DEST = "/home/jeff/sol-h3-h200/worker-outputs"
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
# Any input extension: the worker names inputs by format, e.g. png, jpg, webp, mp4, mov, matroska, wav, mp3.
NAME = re.compile(rf"^({UUID})\.(mp4|json|keyframe\d+\.[a-z0-9]{{1,10}})$")
CHUNK = 8 << 20
SPOT_CHECKS = 20


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def copy_verified(source_path, target_path):
    """Copy through a .partial file with fsync and a read-back SHA-256 check; return the digest."""
    partial = target_path + ".partial"
    digest, size = hashlib.sha256(), 0
    with open(source_path, "rb") as source, open(partial, "wb") as target:
        while block := source.read(CHUNK):
            target.write(block)
            digest.update(block)
            size += len(block)
        target.flush()
        os.fsync(target.fileno())
    if os.stat(partial).st_size != size or sha256_file(partial) != digest.hexdigest():
        os.unlink(partial)
        raise OSError(f"copy verification failed: {target_path}")
    os.chmod(partial, 0o600)
    os.replace(partial, target_path)
    return digest.hexdigest()


def plan_job(job, files, path, cutoff, gateway_root):
    """Return {kind: (action, reason, extra)} for one job's files; reads only."""
    if max(os.stat(p).st_mtime for p in path.values()) > cutoff:
        return {kind: ("keep", "recent", {}) for kind in files}
    if "json" in files:
        with open(path["json"]) as stream:
            status = json.load(stream).get("status")
        if status not in ("succeeded", "failed"):
            return {kind: ("keep", f"worker-{status}", {}) for kind in files}
    plan = {}
    if "mp4" in files:
        # Read by path only: never list gateway/jobs or gateway/videos while the gateway is serving.
        try:
            with open(os.path.join(gateway_root, "jobs", f"{job}.json")) as stream:
                gateway = json.load(stream)
        except FileNotFoundError:
            gateway = None
        if gateway is not None and not gateway.get("video_cached") and gateway["job"].get("status") != "failed":
            return {kind: ("keep", "gateway-pending", {}) for kind in files}
        if gateway is not None and gateway.get("video_cached"):
            local_sha, local_size = sha256_file(path["mp4"]), os.stat(path["mp4"]).st_size
            try:
                archive_size = os.stat(os.path.join(gateway_root, "videos", f"{job}.mp4")).st_size
            except FileNotFoundError:
                archive_size = None
            if local_sha == gateway.get("video_sha256") and local_size == gateway.get("video_bytes") == archive_size:
                plan["mp4"] = ("delete", "archived-identical", {"sha256": local_sha})
            else:
                plan["mp4"] = ("move", "archive-mismatch", {"sha256": local_sha, "archive_bytes": archive_size,
                                                            "gateway_sha256": gateway.get("video_sha256")})
        else:
            plan["mp4"] = ("move", "direct-job" if gateway is None else "gateway-failed", {})
    for kind in files:
        if kind.startswith("keyframe"):
            plan[kind] = ("delete", "input", {})
    for kind in files:
        plan.setdefault(kind, ("keep", "record", {}))
    return plan


def handle(port, job, files, args, target_folder):
    folder = os.path.join(args.local, port)
    path = {kind: os.path.join(folder, name) for kind, name in files.items()}
    sizes = {kind: os.stat(p).st_size for kind, p in path.items()}
    entries = []
    for kind, (action, reason, extra) in plan_job(job, files, path, args.cutoff, args.gateway).items():
        entry = {"port": port, "job": job, "file": files[kind], "bytes": sizes[kind], "action": action,
                 "reason": reason, **extra}
        try:
            if args.apply and action == "delete":
                os.unlink(path[kind])
            elif args.apply and action == "move":
                os.makedirs(target_folder, mode=0o700, exist_ok=True)
                entry["sha256"] = copy_verified(path[kind], os.path.join(target_folder, files[kind]))
                entry["moved_to"] = os.path.join(target_folder, files[kind])
                if kind == "mp4" and "json" in files:
                    copy_verified(path["json"], os.path.join(target_folder, files["json"]))
                os.unlink(path[kind])
        except Exception as error:  # record and continue with the other files
            entry.update(action="error", reason=f"{action}: {error!r}")
        entries.append(entry)
    return entries


def spot_check(changed, args):
    """Re-check a random sample of what was deleted or moved; return (files checked, problems)."""
    checked, problems = 0, []

    def sample(entries):
        nonlocal checked
        picked = random.sample(entries, min(SPOT_CHECKS, len(entries)))
        checked += len(picked)
        return picked

    def local_exists(entry):
        return os.path.exists(os.path.join(args.local, entry["port"], entry["file"]))

    for entry in sample([e for e in changed if e["reason"] == "archived-identical"]):
        try:  # the archive copy is the one that remains: re-hash it
            ok = sha256_file(os.path.join(args.gateway, "videos", entry["file"])) == entry["sha256"]
        except OSError:
            ok = False
        if not ok or local_exists(entry):
            problems.append(entry)
    for entry in sample([e for e in changed if e["action"] == "move"]):
        try:
            ok = (os.path.getsize(entry["moved_to"]) == entry["bytes"]
                  and sha256_file(entry["moved_to"]) == entry["sha256"])
        except OSError:
            ok = False
        if not ok or local_exists(entry):
            problems.append(entry)
    problems += [e for e in sample([e for e in changed if e["reason"] == "input"]) if local_exists(e)]
    return checked, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="act; without it, only report the plan")
    parser.add_argument("--manifest", help="gzipped JSON-lines log of every delete and move "
                                           "(default <dest>/<host>/manifest-<UTC>.jsonl.gz)")
    parser.add_argument("--local", default=LOCAL, help="the workers' output root on this node")
    parser.add_argument("--gateway", default=GATEWAY, help="the gateway's state root (jobs/, videos/)")
    parser.add_argument("--dest", default=DEST, help="where worker-only videos are moved")
    parser.add_argument("--min-age-hours", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.cutoff = time.time() - args.min_age_hours * 3600
    host = socket.gethostname().split(".")[0]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    mode = "APPLY" if args.apply else "DRY RUN"
    if not os.path.isdir(args.local):
        print(f"{host} {mode} {stamp}: no {args.local} on this node; nothing to do")
        return 0
    free_before = shutil.disk_usage(args.local).free
    jobs, records_only = [], 0
    for port in sorted(os.listdir(args.local)):
        if not os.path.isdir(os.path.join(args.local, port)):
            continue
        groups = collections.defaultdict(dict)
        for name in os.listdir(os.path.join(args.local, port)):
            match = NAME.match(name)
            if match:
                groups[match.group(1)][match.group(2)] = name
        for job, files in sorted(groups.items()):
            if set(files) == {"json"}:
                records_only += 1  # cleaned before (or never had files): nothing to do, nothing to read
            else:
                jobs.append((port, job, files))
    manifest = None
    if args.apply:
        manifest = args.manifest or os.path.join(args.dest, host, f"manifest-{stamp}.jsonl.gz")
        os.makedirs(os.path.dirname(manifest), mode=0o700, exist_ok=True)
    summary = collections.defaultdict(lambda: [0, 0])
    changed = []
    started = time.time()
    with (gzip.open(manifest, "wt") if manifest else open(os.devnull, "w")) as log, \
            ThreadPoolExecutor(args.threads) as pool:
        futures = {pool.submit(handle, port, job, files, args, os.path.join(args.dest, host, port)): (port, job)
                   for port, job, files in jobs}
        for future in as_completed(futures):
            try:
                entries = future.result()
            except Exception as error:  # planning failed: nothing was changed for this job
                port, job = futures[future]
                entries = [{"port": port, "job": job, "bytes": 0, "action": "error", "reason": f"plan: {error!r}"}]
            for entry in entries:
                key = (entry["action"], entry["reason"].split(":")[0])
                summary[key][0] += 1
                summary[key][1] += entry["bytes"]
                if entry["action"] == "error":
                    print("ERROR", json.dumps(entry), flush=True)
                if entry["action"] != "keep":
                    log.write(json.dumps(entry) + "\n")
                    if entry["action"] != "error":
                        changed.append(entry)
    errors = sum(count for (action, _), (count, _) in summary.items() if action == "error")
    print(f"{host} {mode} {stamp}: {len(jobs)} jobs with files, {records_only} record-only, in "
          f"{time.time() - started:.0f} s; local free {free_before / 1e9:.1f} -> "
          f"{shutil.disk_usage(args.local).free / 1e9:.1f} GB")
    for (action, reason), (count, size) in sorted(summary.items()):
        print(f"  {action:6} {reason:18} {count:6} files {size / 1e9:8.2f} GB")
    if not args.apply:
        return 1 if errors else 0
    checked, problems = spot_check(changed, args)
    for entry in problems:
        print("SPOT CHECK PROBLEM", json.dumps(entry), flush=True)
    print(f"spot check: {checked} files re-checked, {len(problems)} problems; manifest {manifest}")
    return 1 if errors or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
