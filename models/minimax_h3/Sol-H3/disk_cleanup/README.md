# Daily worker disk cleanup

Each H3 worker keeps every job's files on its node's system disk (`/var/tmp/jeff-sol-h3/sol-h3-service/<port>/`):
the output MP4, the job record, and the request's uploaded inputs (keyframes, Ref2VA reference images, videos and
audio). Workers refuse new jobs (507, `storage_paused`) below 20 GiB free. Under Ref2VA RL load a node fills by about
16 GB a day, and the cleanup was run by hand seven times between 2026-11-11 and 11-30.

Since 2026-12-03 it runs every day at 03:30 UTC. The deployment owner approved it running unattended and chose to
delete the uploaded inputs instead of moving them to shared storage, which is 90% full.

## What it does

`cleanup.py` runs on each node. It only touches jobs whose worker record is settled (succeeded or failed) and whose
files are all at least 2 hours old:
- **Output MP4.** Deleted only when the gateway archived it and the archive copy has the same SHA-256 and size.
  A gateway job that is still pending keeps all its files. A video that exists only on the worker (a direct job, a
  failed gateway job, an archive mismatch) is moved to `worker-outputs/<host>/<port>/` with a copy of its record.
- **Uploaded inputs** (`<id>.keyframe<N>.<ext>`). Deleted. The caller has them, and the job records keep their
  SHA-256.
- **Job records** (`<id>.json`) stay: they answer status and idempotency lookups.

After it applies, it re-checks a sample: archive copies of deleted duplicates are re-hashed, moved copies are
re-hashed, and deleted files must be gone. Any error or failed check makes the run exit 1.

It reads gateway records and archive files by path only. Never list `gateway/jobs` or `gateway/videos` while callers
are active.

## Files

The live copy is `/home/jeff/sol-h3-h200/deployment/disk-cleanup/` on the gateway VM; the repo copy is
`Sol-H3/disk_cleanup/`.
- `run.sh [dryrun|apply] [node ...]` runs `cleanup.py` on every node in `NODES` at once, through Slurm. It uses our
  running job on the node (`srun --overlap`), or a short CPU-only job when there is none. Update `NODES` with the
  fleet.
- `runs/<UTC>-<mode>/` holds each node's output and a gzipped manifest of every delete and move.
- `actions.log` gets one line per node per run.
- `h3-disk-cleanup.service` and `h3-disk-cleanup.timer` are the systemd user units. `ConditionHost` keeps them on the
  gateway VM, because `~/.config/systemd/user` is on the shared `/home`.

## Operating it

```bash
tail actions.log                                   # the latest runs
systemctl --user list-timers h3-disk-cleanup.timer # the next run
journalctl --user -u h3-disk-cleanup               # a failed run
bash run.sh dryrun 048                             # plan only, one node
systemctl --user stop h3-disk-cleanup.timer        # pause (disable it as well to stay off after a reboot)
```

Install or update: copy the files into the live directory, copy the two units into `~/.config/systemd/user/`, then
`systemctl --user daemon-reload && systemctl --user enable --now h3-disk-cleanup.timer`.
