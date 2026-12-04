# H3 service design and redeployment runbook

This is the operating contract for Jeff's self-hosted **H3-Base FL2VA + few-step
adapter** service: SMD-H3 E since 2026-11-21, the four-step FastH3 adapter before
([adapter profiles](README.md#adapter-profiles)). It covers `serve.py`, `serve_node.py`, `gateway.py`, and
the launchers in this directory. It does not use the separate SGLang deployment
instructions at the repository root.

**State on 2026-12-04, 19:52 UTC.** The 12 Ref2VA workers serve production again on the six H200 nodes
(Slurm 200–205), each smoke-tested at 512 and 768 before admission (24/24 renders, 4 forwards).
- **Release since 03:25 UTC:** `20261204-ref2va-res512-edf374807804`, the 4-step `sol_bsa` release plus opt-in
  512-pixel output for a private gateway ([Ref2VA workers](#ref2va-workers)). Production requests still render at
  768.
- **From 18:00 to 19:52 UTC production `ref2va` had no workers** (422). The nodes ran T2V/I2V workers with the SMD
  T2VA 4-step student from 18:14 to 19:46, behind a private gateway, for a renderer study
  ([T2V/I2V 4-step workers](#t2vi2v-workers-with-smd-t2va-4-step)).
- `t2va` and `fl2va` on the main gateway still get a 422: no T2V/I2V worker is in its pool.

**State on 2026-12-04, 00:24 UTC.** The 12 Ref2VA workers run the **SMD Ref2VA 4-step** student
(`smd-ref2va-4step`) with `sol_bsa`, at the user's request. Slurm 143–148, release
`20261204-ref2va-smd4-8689e2b37868`, record `deployment/ref2va-smd4-solbsa-20261204/`. Nodes, ports and every
other setting are those of 12-03 ([Ref2VA workers](#ref2va-workers)).
- **Eval-200 A/B** against the 8-step `sol_bsa` renders of the same exact requests: 0.58x the time, but judged
  worse, 39.1% [33.5, 44.9] ([A/B report](evals/ref2va-smd4-vs-smd8-solbsa-20261204/README.md)). The user chose
  to keep 4-step after it. The 8-step LoRA is still on every node.
- **Before an RL run or eval uses this pool,** confirm which student it should render with: the 4-step and 8-step
  students are different renderers.

**State on 2026-12-03, 23:06 UTC.** The 12 Ref2VA workers run **`sol_bsa` attention** at the user's request
(Slurm 137–142, record `deployment/ref2va-solbsa-20261203/`). Nodes, ports, release and every other setting are
unchanged ([Ref2VA workers](#ref2va-workers)).
- The dense workers they replace had run outside Slurm since the NODE_FAILs below. The pool excluded them first,
  then a SIGTERM to each node's `serve_node.py` stopped them.
- On the 200-request Ref2VA eval, against the dense renders of the same exact requests: 0.63x the time, judged
  equal, but a different video for the same seed ([A/B report](evals/ref2va-solbsa-vs-dense-20261203/README.md)).

**State on 2026-12-03.** Worker disks are cleaned automatically every day at 03:30 UTC, and uploaded inputs are
now deleted instead of moved ([Capacity](#capacity-retention-and-incident-response)). Slurm marked all six worker
jobs (110-115) NODE_FAIL on 12-01/02; the workers kept serving, but Slurm lists the nodes as idle.

**State on 2026-11-30.** All six H200 nodes serve **`ref2va` only**: 12 four-GPU SMD Ref2VA workers on
002/003/005/006/023/048 (Slurm 114/115/111/112/113/110), 48 GPUs.
- The user asked for this on 2026-11-30, after the joint RL run (GMI job 1548) ended.
- The gateway is unchanged. With no SMD-E worker, `/healthz` `api` is the Ref2VA contract, and `t2va`, `fl2va` and the
  original form get a 422. verl's `check_unified_api` therefore fails: a T2V/I2V caller needs SMD-E workers back first.
- **Restoring SMD-E.** The T2V `transformer` was deleted on every node to make room for Ref2VA. Copy it back from
  `deployment/staging/` (checked against its manifest, about 4 min per node), then resubmit the node's stopped
  SMD-E entry in `deployment/jobs.json`.
- **Records.** `deployment/unified-ref2va-20261128/` (README section 2026-11-30) and the worker-output cleanup
  `deployment/worker-output-cleanup-20261130T2153Z/`. That cleanup also moves Ref2VA reference videos and audio to
  `worker-outputs/`.

**State on 2026-11-28.** One gateway serves both checkpoints and all three tasks
([Ref2VA workers](#ref2va-workers)), 16 workers on 48 H200 GPUs:
- `t2va` and `fl2va`: 8 two-GPU SMD-E workers on 002 and 003 (Slurm 102, 103), unchanged since 2026-11-21.
- `ref2va`: 8 four-GPU SMD Ref2VA workers on 005, 006, 023 and 048 (Slurm 111, 112, 113, 110), which served
  SMD-E until that morning. The user chose this split.
- The gateway runs the code that routes by task and `--max-body-mib 128`; record
  `deployment/unified-ref2va-20261128/` (README, rollback, checks). The H100 workers below and the separate GMI
  Ref2VA gateway are stopped.

**State on 2026-11-26.** The gateway routes to 27 SMD-E workers on 60 GPUs:
- the 20 H200 workers described below;
- four more on 048 since 2026-11-24 (Slurm 106, `deployment/add-048-20261124/`);
- since 06:01 UTC on 2026-11-26, three four-GPU workers on H100 (GMI Slurm 1461 and 1462), behind reverse tunnels.
For the same request and seed, the H100 workers render a different video than the H200 workers. The user admitted
them knowing this ([H100 workers](#h100-workers-on-another-cluster)). `deployment/jobs.json` lists the H200
allocations, and its `h100_workers_20261126` section lists the H100 ones.

**State on 2026-11-23 (H200).** Since 2026-11-21, 20 two-GPU H200 workers serve **SMD-H3 E** through the
unchanged gateway, in both request forms, with
[overlapped output publication](#overlapped-output-publication) (`H3_ASYNC_PUBLICATION=1`).
They accept prompts of up to 16,000 characters.
- **Allocations.** Five allocations hold all eight GPUs on
  `dc02-gpu-{002,003,005,006,023}.internal.bigbeargpu.cloud` (Slurm 102, 103, 104,
  101, 105), four workers each on ports 18080–18083.
  - They run the read-only release
    `/home/jeff/sol-h3-h200/releases/20261121-smd-e-11eeb3f94d12/Sol-H3` with
    `H3_ADAPTER_PROFILE=smd-e-8step` and `H3_GATE_FAILURE=off`.
  - Each `/healthz` reports its `release.source_sha256`, its `adapter` and
    `gate_failure_policy: off`.
  - `deployment/jobs.json` records them. Evidence is in `deployment/smd-e-20261121/`.
  - Its `launch.sh` copies the E LoRA from `deployment/staging/sol-h3-checkpoints/SMD-E/` next to MiniMax-H3
    on each node.
- **Validation on 2026-11-21.**
  - 80 direct jobs covering every worker and 20 through the gateway URL.
  - The H3 preflight of the RL run `grpo-mixed-hydrogen-group8-16h100-20261118-toolc-16k`
    (`check_unified_api`, `require_h3_pool` with 20 workers) passes on the live `/healthz`.
  - At 1344×768, generation (`pipeline_s`) takes 88–91 s for 345-frame T2V and 93–99 s for
    I2V. MP4 writing adds 1–4 s. Memory peaks at 122.9 GiB.
  - Every pixel-relevant setting matches songyang's workers (`settings-comparison.md` there).
  - Stored test requests of songyang's SMD-E service on 035/067 decode to the same frames and audio up to video
    encoding (`parity-compare*.jsonl`, `README.md` there).
- **Production.** From 06:24 UTC on 2026-11-21 to 18:07 UTC on 2026-11-23 the gateway completed 63,198 jobs,
  nearly all from the verl RL runs `grpo-mixed-hydrogen-group8-16h100-*-smd-cir` (GMI Slurm 1225–1229 and 1261).
  All succeeded and were archived.
  - On the worker, start to finish (MP4 included, queueing excluded): median 58 s, p99 96 s, max 109 s.
    Generation alone (`pipeline_s`): median 55 s, max 101 s.
  - Jobs 1225–1229 ended for training reasons, not rendering ones.
  - Callers lost 12 renders when their own SSH tunnels stalled (16:40 UTC on 11-21 and 10:15 UTC on 11-22). The
    gateway and workers stayed healthy.
  - Job 1261 stopped at 18:10 UTC on 2026-11-23. One download returned 404 two seconds after its job reported
    `succeeded`, most likely because of an operator's directory scan
    ([Storage](#storage-isolation-and-safeguards)).
- **Disk.** Worker outputs were cleaned three times: at 06:39 and 15:06 UTC on 2026-11-21, and at 03:16 UTC on
  2026-11-23 (`deployment/worker-output-cleanup-20261123T0316Z/`). The last left 112 GB free per node, about 3.5 days
  of RL load ([Capacity](#capacity-retention-and-incident-response)). `/var/tmp/jeff-h3-base-fl2va` (another project)
  holds 145 GB on each node.
- **Fleet freeze.** Since 18:22 UTC on 2026-11-23 the fleet serves RL job 1335. It continues job 1261
  (`grpo-mixed-hydrogen-group8-16h100-20261122-s190-nocall-smd-cir`, from 23:25 UTC on 2026-11-22) until about
  2026-11-25 23:25 UTC.
  - Its operators rely on the profile, gate and worker count. Do not change them while it runs without telling
    its operators.
  - They decided to keep their runs on these H200 workers only (see H100 below). On 2026-11-26 the user admitted
    three H100 workers anyway.
- **The 2026-11-18 FastH3 fleet.** Release `20261118-prompt-16k-f2ff5008346a`, Slurm 52–56, was stopped on
  2026-11-20 (`deployment/stop-20-workers-20261120T211328Z/`). Its 16,000-character memory test still bounds the
  worst case: 129.7 GiB allocated at 345 frames on the widest canvas, under the 132.8 GiB cap.
- **Slurm can lose an allocation.** Requeues on 2026-11-13/14 marked the previous jobs
  (25–29, 37) FAILED while their original steps kept serving, so Slurm showed the
  nodes idle. If workers answer but `squeue` lists no `h3-api-*` job, `scancel`
  cannot stop them: drain, send SIGTERM to the node's `serve_node.py`, wait a minute
  for the ports' TIME_WAIT to clear (preflight binds them), then submit.
- Since 17:47 UTC on 2026-11-09, 067 runs other users' jobs
  (`deployment/release-2-nodes-20261109T174700Z/`). `pool.json` excludes its
  origins; leave it alone. 048, released at the same time, rejoined the fleet on 2026-11-24.
- 035 (Slurm 57) was drained and released at 19:41 UTC on 2026-11-18 at the user's
  request; no job failed. Since about 20:04 it runs another user's job. `pool.json`
  keeps its four origins excluded. The record `deployment/release-035-20261118/` says
  how to bring it back.
- Workers cap PyTorch's pool at 95% of the GPU after warmup (132.8 GiB), the H200
  default.
- The gateway host is `VM-187-Konsttech`, and user lingering is enabled. The hourly
  watchdog runs the release's watchdog files and restarts each worker with its
  allocation's release, publication mode, adapter profile and gate setting.
- Since the cluster rebuild, `/raid` is root-owned. The fleet uses
  `/var/tmp/jeff-sol-h3` on each node. Its `launch.sh` sets `H3_BIND_HOST` to the
  node's `10.2.201.*` address, because the full hostname resolves to a USB
  link-local address.
- The 32-worker fleet of 2026-11-07 (Slurm 10–17, code `3718c71`) passed the
  extended validation on 2026-11-08: 256 mixed requests at 64-client concurrency
  and the T2V/I2V matrix (`deployment/fleet-32-dc02-20261107/finish-20261108/final-report.json`).
  Its inventory is under `previous_inventory` in `jobs.json`; do not use its job IDs.
- **H100, 2026-11-23 (SMD-E).** Three four-GPU SMD-E workers on GMI gpu-001 and gpu-005 (Slurm 1267 and 1268)
  reached the gateway host through reverse tunnels. For the same request and seed they rendered a different video
  than the H200 workers (18–31 dB PSNR), so they were not admitted. They were stopped at 04:02 UTC. On
  2026-11-26 they were restarted as Slurm 1461 and 1462 and admitted at the user's request; see
  [H100 workers](#h100-workers-on-another-cluster).
- **H100, 2026-11-06.** Eight four-GPU H100 workers with sharded weights ran on GMI
  nodes gpu-001/004/005/006. On that cluster's Slurm, whose job IDs restarted after a
  rebuild, they were jobs 6, 5, 7 and 8. Each node ran two workers on loopback ports
  18080–18081, launched from `deployment/h100-fleet-20261106/`.
  - All eight passed direct validation (40 requests), then served a direct evaluation
    run.
  - **Stopped 2026-11-06 04:52 UTC at the user's request** (`scancel 5 6 7 8`); see the fleet README.
  - They never joined the gateway pool: the gateway host's SSH key had changed and
    was not confirmed (see [H100 workers](#h100-workers-on-another-cluster)).
  - The 2026-10-28 attempt (Slurm 3435) had failed because whole-pipeline ranks do not
    fit in 80 GB.

Do not interpret this document or a stale registry as an instruction to restart or
stop workers.

## Fixed caller contract

| Item | Contract |
|---|---|
| External base URL | **`http://10.2.201.187:18080`** |
| Gateway login from this workstation | `ssh h200-login` (configured relay and login key; see README) |
| Deployment root on that cluster | `/home/jeff/sol-h3-h200` |
| Bearer token | Existing `deployment/token`; keep private and preserve it |
| Submit | `POST /v1/videos` with the original JSON `{prompt, duration (5 or 10), seed}`, or the SGLang form `{task (t2va or fl2va), prompt, conditions, target, seed}` ([API.md](API.md#sglang-form)) |
| Request size | At most 128 MiB since 2026-11-28 (twelve Ref2VA references; 28 MiB before); a base64 first frame can be up to 20 MiB |
| Caller job ID | Optional `Idempotency-Key: <lowercase UUID>` header; it becomes the job ID |
| Poll / download | `GET /v1/jobs/{id}` / `GET /v1/jobs/{id}/video`, or SGLang's `GET /v1/videos/{id}` (`completed`) / `GET /v1/videos/{id}/content`; success includes `video_sha256` |
| Media | 24 FPS, stereo audio, eight transformer forwards (SMD-H3 E; four with FastH3 before 2026-11-21); 1344×768 by default, six aspect ratios or the first frame's own; 124–345 frames; `ref2va` 107–362 frames |

The caller-facing reference, with a tested example client, is [API.md](API.md);
keep it in step with this contract. The base URL, bearer token, API paths, and
existing job IDs survive worker pool changes. Preserve the gateway's `jobs/`, `videos/`, `uncertain/`, `pool.json`, and
`endpoint.json`. Worker ports are internal; retaining their existing ranges is
still useful when replacing an allocation on the same host. **Never move the
gateway onto a GPU Slurm allocation.**

`h3-gateway.socket` owns the listener on the persistent login host.
`deploy_h200_gateway.sh` checks the pinned `gateway/endpoint.json` and refuses
address drift. Ordinary worker scaling requires neither running that installer
nor restarting the gateway. Updating gateway code requires a service restart;
keeping the socket open preserves the address but does not guarantee that an
in-flight HTTP request survives a process restart. The new process reads every job
record before it answers, 32 at a time. One at a time, 175,000 records took 35 minutes on
2026-11-05, and 470,000 would have taken about three hours; in parallel they took about 2.3 ms
each. Restart only when the API can be unavailable that long.

Clients outside the private network use their own SSH tunnel, as described in
[the access guide](README.md#access-the-deployed-h200-service). Cluster access
and the token must be provisioned through the deployment owner. Do not copy a
private key into a document or put the bearer token into shell arguments/logs.
The prompt rewriter continues to use the gateway URL, independently of GPU type
and worker count.

## Request ownership, concurrency, and failures

```mermaid
flowchart LR
    Caller[Callers / prompt rewriter] --> Gateway[Fixed CPU gateway :18080]
    Registry[Node registries + pool configuration] --> Gateway
    Gateway --> H200[H200 workers: 2 GPUs each]
    Gateway --> H100[H100 workers: 4 GPUs each]
    H200 --> Archive[Gateway video archive + job records]
    H100 --> Archive
    Archive --> Gateway
```

Each worker runs one generation at a time, with eight waiting requests; with
[overlapped publication](#overlapped-output-publication) it can also be publishing
its previous video. The gateway chooses a healthy worker using observed queue
depth, accepted jobs, and submissions in progress. This is a bounded worker queue, not a durable global
queue for an arbitrary batch of 400 requests. With `W` healthy workers, there
are `W` generation slots and up to `8 × W` waiting slots. A useful initial caller
limit is `W` for latency-sensitive callers. Batch callers should keep about
`2 × W` jobs in flight. Recalculate after scaling; this is not a guarantee against
rejection or failure.

**Why `2 × W`.** From Oct 29 to Nov 2, sixteen workers were generating 46% of the time
(63% in busy hours). Every idle gap was a worker waiting while its caller polled,
downloaded, and submitted the next job, a median of 8 s. With about `2 × W` jobs in
flight, every worker has its next job queued, at the cost of up to one generation of
queueing per job. The analysis scripts are `util.py`, `newshape.py`, and `gaps.py`
in `deployment/stability-review-20261102/`.

**Time per job** depends on three things:
- the clip's length and task;
- whether the worker process has already compiled that prompt length;
- whether the sparse attention's numerical check rejected that length.

Measured on 2026-11-05, as processing time per video on two-GPU workers with the
serving cap:

| Clip | Warm, sparse | Warm, dense fallback | First request of a new length |
|---|---|---|---|
| 124 frames, 5.2 s | T2V 13.5 s, I2V 15.2 s | 17–19 s | 26–28 s |
| 243 frames, 10.1 s | T2V 32 s, I2V 34 s | 46–48 s | 42–53 s |
| 345 frames, 14.4 s | T2V 52 s, I2V 56 s | 79–82 s | 65–90 s |

The dense fallback ran for 6–25% of 5- and 10-second requests and for about half
of 14-second ones. A rejected length stays dense for the life of the worker
process. A 14.4-second clip occupies a worker about as long as four 5-second
clips, so size concurrency by worker time.

A job stays on the worker that accepted it, including while that worker is
excluded from new dispatch. The gateway copies and checks the MP4 before
publishing success. It keeps retrying status/archive operations after a transient
failure, without generating the video again. Completed archives remain available
with an empty worker pool, provided their storage is readable.

| Result | Caller behavior |
|---|---|
| 202 | Save the returned ID and poll it. With a key, repeating the same POST returns this job in its current state |
| 400 | `Idempotency-Key` is not a lowercase canonical UUID |
| 409 | The key was already used with different inputs (prompt, seed, duration or target, task, or first frame); nothing new started |
| 411, 413, 422 | No `Content-Length`, body over 28 MiB, or invalid or unsupported fields (including an undecodable first frame); fix the request |
| 429 | Request rejected before acceptance; retry with backoff and jitter |
| 503 | No worker currently available or service not ready; back off |
| 507 on POST | Storage rejected admission before acceptance; wait for recovery |
| 502 with `detail.id` / `detail.status_url` | Worker accepted, but gateway could not persist the route; poll that ID, **do not resubmit** |
| Other 502, POST timeout, or lost response | With a key: repeat the same POST and key; it is never generated twice. Without a key: do not repeat automatically; reconcile `uncertain/` |
| Terminal `failed` job | Read `error_code`; to regenerate, submit again with a **new** key |

### Caller job IDs

A caller that sends `Idempotency-Key` chooses the job ID: the gateway uses the
key as the job ID and passes it to the worker in the same header. There is no
separate request table and no new endpoint; `GET /v1/jobs/{key}` is the lookup.
Requests without a key get a random ID and behave as before. Gateway `/healthz`
reports `idempotency_key: true`, so a client can detect support.

- **Repeat.** Same key and inputs return the existing job, including a failed
  one. Different inputs return 409; a first frame is compared by its SHA-256. Concurrent repeats share one dispatch in the
  single gateway process.
- **Ambiguous outcome.** Before each POST the gateway writes
  `uncertain/<id>.json` naming the chosen worker. A repeat asks only that worker
  for the ID: found means adopt it; 404 means it was never accepted, so dispatch
  once more; no answer returns 502 again. A refused connection or connect timeout
  means nothing was sent, so the gateway tries the next worker at once.
- **Workers.** A worker returns its saved job for a repeated ID even when its
  queue is full, it is still loading, or the job failed. The gateway dispatches
  only to workers whose `/healthz` reports `idempotency_key: true`, so a worker on
  older code is never sent work; upgrade workers with the gateway.
- **SGLang form.** The gateway sends these requests only to workers whose
  `/healthz` reports `api.version` 2 and an `api.num_frames.max` that covers the
  request. With none ready it answers 503 with `Retry-After`. Original-form requests
  can go to any ready worker, so workers can be upgraded one at a time.
- **First frames.** The submission journal and job records keep each first frame
  only as format, size, and SHA-256, never as base64. The worker stores the image
  next to the job record, as `<id>.keyframe0.<ext>` in its output directory.
- **Failure codes.** Failed jobs carry `error_code`: `worker_restarted`,
  `inference_failed`, or `storage_failure` from the worker, and `worker_lost`
  from the gateway when a job's worker has been unreachable for 10 minutes (or
  an ambiguous submission is at least 10 minutes old and its worker still does not
  answer). Every code permits one explicit regeneration with a new key. A late
  result from a lost worker is never archived.
- **Results.** Successful status includes `video_sha256` and `video_bytes` of the
  archived MP4. Downloads can be repeated; nothing expires.

Not provided: a separate request lookup, cancellation, a regeneration endpoint,
or a second gateway. Deduplication lives in the gateway's `jobs/` and
`uncertain/` and in each worker's output directory; deleting them forgets those
IDs. The one token is the only caller scope. If the gateway process dies after
worker acceptance while both job-record and journal writes are failing, it can
still lose a keyless accepted ID. Worker restart still marks interrupted jobs
failed instead of replaying GPU work. Do not promise zero failed requests or
transparent recovery from node loss.

## Overlapped output publication

`H3_ASYNC_PUBLICATION=1` (`serve.py --async-publication`) lets a worker generate
the next video while it publishes the previous one. The launcher default, `0`,
publishes each MP4 before the next generation starts, as before. Since 2026-11-09 the
H200 fleet runs with `1`, which its `launch.sh` sets
([Roll out overlapped publication](#roll-out-overlapped-publication)).

**What changes.** After generation, rank zero copies the video into pinned host
memory and the GPU starts the next job. A background thread on rank zero finishes
the previous MP4: the rest of the x264 encode, the audio mux, inspection, fsync, the
atomic rename, and the terminal job record (`output_publication.py`). At most one
publication runs per worker. When the next video is ready to stage before the
previous publication ends, it waits for that slot, so a worker never holds more
than one encoder or one set of pinned frames besides the generation on its GPUs.
The model, adapter, request identities, media, queue capacity of eight, and the
two-GPU topology are unchanged. Model calls, CUDA work, and every collective stay
on the main thread. Warmups always publish synchronously, so readiness still
follows complete outputs.

**Expected gain.** In the r3 training run (42,738 videos) the time after
generation averaged 2.27 s of 40.9 s: 1.2 s for 5-second clips, 2.4 s for 10-second
clips, 3.4 s for 14-second clips. Because it grows with clip length, it is mostly
the encode tail, which this overlaps. The copy off the GPU and the rank handshake
stay on the GPU's path. The gain appears only when a worker already has its next
job waiting, which was true for 84% of r3 jobs. That allows at most 5.9% more videos
per worker-hour; an estimated 4–5%, less if the four workers on a node compete for
CPU. A job's own latency does not shrink, because it still reports success after its
MP4 is published; queued jobs start earlier.

**Measured on 2026-11-09.** One request (243-frame `fl2va`) produced byte-identical
videos in both modes on four workers:
- Synchronously, each video occupied the GPU for 28.18 s: a 26.29 s pipeline plus
  1.88 s of publication.
- Overlapped, the GPU slot averaged 26.12 s, 7.3% less. The pipeline did not slow down.
- The 2.79 s publication ran behind the next generation, 0.9 s slower than when it
  blocked the GPU. So a job that has no successor finishes about 0.9 s later.

The paired 64-job benchmark has not been run. GPU memory does not grow: the decoded video leaves the GPU when
it is staged, in both modes.

**Caller contract.** Status values stay `queued`, `running`, `succeeded`, and
`failed`, and the gateway needs no change or restart. A video is `running` until
its MP4 is published and its record written. While running, a job has an additive
`stage`: `generating`, `staging` (including the wait for the publication slot), or
`publishing`. `processing_s` keeps its meaning, generation start through
publication, and `pipeline_s` is unchanged.

**Timings.** Every job records `generation_started_at`, `generation_finished_at`,
`publication_mode`, `gpu_slot_s`, and `host` (resident memory, CPU time, load, and
PyTorch's pinned host pool, `pinned_gib`/`pinned_peak_gib`). Overlapped jobs add:
- `staged_at` and `published_at`: wall-clock times;
- `publication_slot_wait_s`: how long the video waited for the previous publication;
- `publication_tail_s`: staging to the published MP4;
- `encoder`: the encoder's phase timers. Its `elapsed_s` includes staging and the
  phases overlap, so do not add them up.

Adjacent jobs overlap, so the sum of `processing_s` no longer measures how long a
worker was occupied. Use `gpu_slot_s` (generation start to staging, including the
slot wait) or the `generation_started_at`..`staged_at` intervals, which do not
overlap, together with GPU telemetry. Do not reuse the r3 occupancy calculation
unchanged, and do not quote the 2.27 s as a measured saving.

**Health.** `/healthz` adds `gpu_active_job`, `publishing_jobs`,
`publication_capacity` (1 when overlapped, 0 otherwise), `publication_mode`,
`release` (`code_dir` and `source_sha256`, a digest of the running Python
sources), `drained`, `fatal_error`, and `process` (rank zero's `rss_gib` and
`cpu_s`, and the node's `load_1m`). `active_job` stays a busy indicator: the job on
the GPU, otherwise the job being published, until it is settled. The gateway
counts it as load. `drained: true` means nothing is queued, held, generating,
publishing, or waiting for a record write.

**Failures.**
- *Output storage.* A filesystem error while publishing (`ENOSPC`, `EDQUOT`, `EIO`,
  read-only, and the others `publish_media` treats as storage) fails that job with
  `storage_failure` and pauses admission at once (507). A video that is already
  generating reaches its staging boundary on every rank. If storage has not
  recovered by then, that job also fails with `storage_failure` and its frames are
  released. Queued requests wait for the usual recovery. Nothing is rendered again
  automatically.
- *Fatal.* Encoder, media, CUDA, and any other unexpected error remain fatal. A
  failed background publication fails its job with `inference_failed`, closes
  admission (status `failed`), and stops every rank at the next staging or command
  boundary.
  - On any fatal error, rank zero fails its held, generating, and queued jobs at
    once. It then gives an in-flight publication up to 10 s, and fails it if it
    is still running.
  - torchrun stops every rank as soon as one exits, and SIGTERM ends a rank at
    once. So in this mode, a rank that fails while serving waits up to 13 s before
    exiting; rank zero's exit ends that wait early.
  - If only the other rank fails, rank zero is stuck in a collective and is killed
    without settling its jobs. Its publication thread can still finish meanwhile.
    The jobs it could not settle fail with `worker_restarted` at the next start, as
    before.
  - The supervisor then restarts the worker. A result that arrives late never
    replaces a failure and is counted once.
- *Records.* A terminal record that cannot be written behaves as before: the job
  shows `running` with `persistence_pending` and the worker reports
  `storage_paused` until the write succeeds.
- *Restarts.* SIGTERM still ends a worker at once. On its next start, every job it
  had queued, generating, or publishing fails with `worker_restarted`, never
  replayed. Leftover `.partial.mp4` files and record temporaries are removed. An MP4
  renamed just before the kill, without its record, is never served.

**Launch settings.** `deploy_node.sh` exports `H3_ASYNC_PUBLICATION` (default `0`)
and `H3_CODE_DIR`, the service code the allocation runs (default
`$H3_DEPLOY_ROOT/Sol-H3`). `serve_node.py` starts every worker, including crash
restarts, from `H3_CODE_DIR` with `--async-publication` when the setting is `1`. It
records both in the node registry as `launch`. The watchdog passes them to
`run-worker.sh`, so its restarts use the same release and mode. `serve.py` refuses a
flag that disagrees with `H3_ASYNC_PUBLICATION`. Publication capacity is fixed at
one in this release.

## Storage isolation and safeguards

The 2026-10-24 incident showed `ENOSPC` and `EIO` on shared registry writes. An
unhandled heartbeat exception entered supervisor cleanup and killed all sibling
workers. Storage was writable again when inspected; those logs do not establish
whether the underlying cause was bytes, inodes, quota, or a transient filesystem
problem. Evidence is retained in
[`runs/minimax_h3_h200_storage_recovery_20261024`](../../../runs/minimax_h3_h200_storage_recovery_20261024/).

| Data | Location / behavior |
|---|---|
| GPU environment, weights, kernel caches | Node-local `$H3_LOCAL_ROOT`; normally `/raid/jeff` on H200 |
| Worker outputs and job records | `$H3_LOCAL_ROOT/sol-h3-service/<port>/`; preserve across restarts |
| Worker logs / readiness files | `$H3_LOCAL_ROOT/sol-h3-supervisor/<registry-name>/` |
| Supervisor stdout/stderr | `$H3_LOCAL_ROOT/sol-h3-supervisor/supervisor-<job>.log` |
| Shared discovery heartbeat | `$H3_DEPLOY_ROOT/deployment/<registry-name>/node.json`; best effort |
| Gateway job state / archive | `$H3_DEPLOY_ROOT/gateway/{jobs,videos,uncertain}/`; persistent storage |

The code now applies these rules:

- JSON records use unique temporary files, flush/fsync, and atomic replacement.
  Failed writes retain the previous record and attempt to remove temporary files.
  This is not a filesystem-wide transaction or a guarantee about remote storage
  surviving power loss.
- Staging is serialized per local root with `flock`. Capacity checks include
  missing checkpoint/environment bytes plus the free-space reserve before a copy
  starts. Existing environments and checkpoints are not overwritten. Prepared
  files on separate mounts are checked too; archive size is an estimate of
  extracted space, not a reservation.
- Admission checks free bytes and available inodes. Defaults are **20 GiB free**
  and at least **128 free inodes**. Actual writes still handle quotas, read-only
  mounts, and races that `df` cannot predict. These are stop thresholds, not
  recommended operating capacity.
- Workers return 507 before accepting a request if its metadata cannot be
  written. For an accepted job, failed metadata writes remain in memory and pause
  further inference/admission until they can be persisted. Status polling remains
  available for those jobs. A terminal result awaiting persistence is exposed as
  `running` with `persistence_pending: true`.
- An output filesystem error after inference is broadcast over the CPU control
  group to all ranks. That request fails; resident ranks can continue after
  storage recovers. CUDA errors, invalid media, numerical failures, and failed
  collectives still terminate the worker. Storage failure during warmup can still
  exceed the supervisor's 30-minute startup deadline.
- A failed shared heartbeat does not stop healthy processes. One unreadable
  registry is isolated. A last valid heartbeat may be used for **up to 300 seconds
  from its timestamp**, always with a fresh worker health probe; after 120 seconds
  it is reported stale. Explicit stopped/failed/disabled records and pool
  exclusions take precedence. An unreadable pool configuration stops new dispatch
  instead of forgetting manual exclusions. Accepted jobs still retain their route.
- The gateway checks the actual `jobs`, `uncertain`, and `videos` paths, including
  when mounted separately. It journals before POST. A known acceptance is tracked
  in memory even if its route cannot be written; a saved acceptance journal can
  reconstruct that route on restart. Archive failures leave the job pending and
  keep retrying its original worker. A saved video is not downloaded again merely
  because its metadata write failed, and completion is counted after persistence.
- `/healthz` includes storage observations, errors, and pending write counts.
  `storage_paused` returns HTTP 503 and removes a worker from new dispatch. This
  is not a reason to kill an already warm worker. Recovery probes resume work
  when storage is writable and the reserve is restored.

These paths handle reported I/O errors. A filesystem call that hangs indefinitely
can still block its process. The gateway host, its persistent storage, and network
remain shared dependencies; there is no second gateway or replicated job database.

**Do not list `jobs/` on the gateway host while callers are active.** After a job's
video is archived, the gateway drops the job from memory. It then answers that job's
status and download requests by reading `jobs/<id>.json` by path, and returns 404 "Unknown
job" if the read finds no file. Records are replaced by renaming a new file over the old one.
- **What happened.** At 18:07 UTC on 2026-11-23 an operator started a read-only `find`
  over `jobs/` (more than 500,000 files) on the gateway host. One job's record was replaced
  at 18:07:06, and its download two seconds later returned 404. The RL trainer treated
  that as fatal and stopped job 1261.
- **Likely cause.** A directory listing on the same MooseFS client can serve the entry
  from before the rename, so the gateway's read found no file.
- **Not proven.** The gateway keeps no access log, so this cannot be confirmed after the
  fact. The record and video were intact, and the same download worked afterwards.
- **Instead.** Read records by job ID, or scan only when no caller is active.

A gateway restart reads every `jobs/*.json` before it answers, 32 records at a time
(`STARTUP_READERS` in `gateway.py`). A single read on the shared MooseFS `/home` takes
about 24 ms, so the old one-at-a-time scan took about seven minutes for 33,521 records
(2026-10-28) and 35 minutes for 175,000 (2026-11-05). The socket keeps the address, but
status and download requests wait until the scan ends. Schedule gateway restarts accordingly.

### Capacity, retention, and incident response

Budget for model + adapter + environment + caches + both worker and gateway video
copies + logs + free reserve. Use the staging manifest for weight sizes and
measured MP4 sizes for output growth:

`daily output bytes = successful jobs/day × mean MP4 bytes`

Each local worker accumulates its share; the gateway accumulates the whole fleet.
More GPUs can fill the archive faster. **No automatic expiry of the gateway archive and no log
rotation is installed** (worker disks are cleaned daily, below). Keep the present indefinite-download
contract until a retention policy is agreed. A future log rotation policy should
bound total log bytes and avoid deleting evidence for an active incident.

**Worker disks under RL load (SMD-E, 2026-11-21 to 11-23).** Each node's four workers wrote
about 1.05–1.1 GB/h of MP4s and first frames, about 25 GB a day. Workers refuse new jobs with
507 below 20 GiB (21.5 GB) free, so a node with 112 GB free lasts about 3.5 days of that load.
`/var/tmp/jeff-h3-base-fl2va` (145 GB per node) belongs to another project; leave it alone.

**Worker cleanup, daily since 2026-12-03.** The deployment owner approved an unattended daily run
and chose to delete uploaded inputs rather than move them to shared storage (`/home` was 90% full).
Under Ref2VA load the inputs were about 72% of what a worker writes, about 16 GB per node per day in
all. [`disk_cleanup/`](disk_cleanup/README.md) holds the code, the units and the operating notes;
the live copy is `deployment/disk-cleanup/` on the gateway VM.
- `h3-disk-cleanup.timer` runs `run.sh apply` at 03:30 UTC. `run.sh` runs `cleanup.py` on every
  node in its `NODES` list at once, through Slurm: inside our job on the node (`srun --overlap`),
  or as a short CPU-only job when Slurm has none.
- It deletes a worker MP4 only when the gateway archived it with the same SHA-256 and size. A video
  that exists only on the worker is moved to `worker-outputs/<host>/<port>/`.
- It deletes uploaded inputs (`<id>.keyframe<N>.<ext>`) and keeps job records.
- It skips unsettled jobs, gateway-pending jobs and anything newer than 2 hours, then re-checks a
  sample. Each run writes `runs/<UTC>-<mode>/` and one line per node in `actions.log`.
- The first run, 2026-12-03 22:05 UTC under live traffic, took 5 s per node and freed about 44 GB
  on each: 64-66 GB to 109-110 GB free (048: 78 to 122). No error, no spot-check problem.
- Until then the cleanup was manual (2026-11-11 to 11-30, records `deployment/worker-output-cleanup-*/`),
  and inputs were moved to `worker-outputs/`. No job failed during any run.

Before sustained traffic, monitor free bytes, inodes, quota, and filesystem errors
on both the gateway and every GPU node. A starting alert policy is free space
below the larger of 100 GiB or two days of measured output growth, plus a low-inode
alert well above 128. Monitor `storage.error`, `storage.pending_writes`, archive
backlog age, worker readiness, and restarts. These are operator recommendations;
no alerting service is installed here.

During an incident, preserve logs, job IDs, pool configuration, and Slurm state;
pause new admissions by merging the affected endpoints into `excluded_workers`.
Check `df -h`, `df -i`, quota, and the storage service's error reports on the actual
mounts. Restore space or fix the filesystem, then let persistence/archive retries
catch up. Keep workers alive while the gateway still needs their videos. Do not
delete `jobs/`, `uncertain/`, or completed archives to make a restart work. Only
remove obsolete staging partials, inactive caches, or old logs after checking
ownership and active jobs. Removing an open log does not necessarily release its
space. A deliberate archive migration needs backups, a read-only/drained cutover,
and verification of old job IDs and hashes before retiring the previous copy.

### Worker crashes, restarts, and the watchdog

**Known crash.** H200 workers crash in attention after a process has seen about
570 distinct prompt lengths (550–675). The error is either cuDNN SDPA
(`mha_graph.execute(...).is_good()`) or the Sol CUTLASS kernel
(`CUDA_LAUNCH_INVALID_CONFIG`). From Oct 29 to Nov 2 that took 15–59 hours per process. Each
crash fails the worker's running and queued jobs (`worker_restarted`, or
`worker_lost` after 600 s); callers regenerate with a new key. PyTorch's pool
stays flat, so the likely cause is kernels loaded outside the pool for each new
length on the GPU with the least free memory; the serving memory cap below leaves
room for them. The analysis and copied logs are in
`deployment/stability-review-20261102/`.

**Restart rule.** `serve_node.py` restarts a worker after every crash:
- A crash after at least 30 minutes of readiness starts a fresh count.
- A worker that fails three starts in a row is disabled; its siblings keep running.
- If every worker on the node is disabled, the supervisor exits with status 1 and
  the allocation ends. Slurm does not requeue it.

Until Nov 2 the three starts counted over the allocation's whole life. That
ended all four H200 allocations on Nov 2 between 09:51 and 13:41 UTC.

**GPU selection.** Workers get their pair by UUID. After a GPU faulted on 0023,
CUDA skipped it and renumbered every later GPU, while `nvidia-smi` indices did
not change.

**Serving memory cap.** On H200, `deploy_node.sh` sets
`H3_SERVING_MEMORY_FRACTION=0.95` by default (since 2026-11-05; `0` disables it).
After warmup each worker releases PyTorch's cached memory and caps the pool at 95%
of the GPU, 132.8 GiB.
- **Why.** Uncapped, the pool grows until the GPU is full. The largest SGLang-form
  requests (8,000-character prompt, 345 frames, 1856×576 canvas, dense fallback)
  left 0.6 GiB free of 140.4 GiB. That leaves no room for kernels and libraries
  outside the pool, which is the condition behind the crash above.
- **Measured with the cap.** On 2026-11-05, 200 requests covered every task,
  canvas, and length:
  - at most 128.0 GiB allocated, with the pool at or below 132.8 GiB;
  - at most 135.1 GiB in use per GPU, leaving at least 5.3 GiB outside the pool;
  - no slowdown compared with the uncapped run.
- **Trial.** 0002 ran with the cap from Nov 2. In the 50 hours to Nov 4 its four
  workers each served 828–848 distinct prompt lengths without a restart. Uncapped
  nodes crashed 41 times in the same period.

The cap must come after warmup. Loading needs more than serving, because about
24 GB of weights are freed during the first warmup. On Nov 2 a cap set at launch
(`PYTORCH_ALLOC_CONF=...,per_process_memory_fraction:0.95`) failed every worker in
`module.to()`.

**Watchdog.** The watchdog is a backstop on the gateway host. `watchdog/` holds the
code and units; the live copy is in `deployment/watchdog/`.
- What it does: once an hour `h3-watchdog.timer` probes every worker. It restarts
  a worker the supervisor has disabled, as an `srun --overlap` step in the same
  job, but only when the worker's GPUs are healthy and idle. The restarted step
  runs under `systemd --user` as `h3-worker-<node>-<port>`.
- What it never does: stop a worker that answers, or submit or cancel Slurm jobs.
- To keep it away from a worker, list the worker in `excluded_workers`.
- Nodes: `NODES` in `watchdog.py` and the node pattern in `run-worker.sh` list the
  fleet's nodes (002, 003, 005, 006, 023, 035, 048, and 067 since the 2026-11-07
  rebuild). The watchdog ignores any other node. Each node's job must be named
  `h3-api-<node>-p18080`. Since 2026-11-09, `excluded_workers` keeps it away from
  048 and 067, which run another user's jobs, and since 2026-11-18 from the
  released 035.
- Restarted workers: `run-worker.sh` starts a worker with the same environment and
  arguments as `serve_node.py`, including `H3_SERVING_MEMORY_FRACTION=0.95`. It also
  takes the allocation's launch settings, which `watchdog.py` reads from the node registry's `launch` block:
  - the publication mode and code directory;
  - since 2026-11-21, the worker's adapter profile and the gate setting (arguments 5 and 6).

  Install the watchdog files of the release the fleet runs. With older files, a restart would come back with
  the default FastH3 profile and the gate on, a silently mixed fleet. The watchdog
  restarts a worker only when that registry belongs to the node's running job.
  Allocations started before these settings existed restart as before:
  synchronous, from the shared `Sol-H3/`. After changing either file, compare them
  with `watchdog/env_check.py`, which also checks each worker's code directory:
  `srun --jobid=<job> --overlap --nodes=1 --ntasks=1 python3 env_check.py run-worker.sh`.
- Shared `/home`: `~/.config/systemd/user` is on shared `/home`, so the unit has
  `ConditionHost=` and the script takes a host-local lock in `/run/user/<uid>`.
  On Nov 2 a lock on shared storage, held by another host's copy of the timer,
  silently blocked every run from 06:00 to 17:06.
- Install, check and pause:

  ```bash
  cp watchdog/watchdog.py watchdog/run-worker.sh watchdog/env_check.py /home/jeff/sol-h3-h200/deployment/watchdog/
  cp watchdog/h3-watchdog.{service,timer} ~/.config/systemd/user/
  systemctl --user daemon-reload && systemctl --user enable --now h3-watchdog.timer
  python3 deployment/watchdog/watchdog.py --dry-run   # report only; a healthy run ends with "summary:"
  systemctl --user stop h3-watchdog.timer             # pause
  ```

Neither the supervisor nor the watchdog sends alerts. Check the watchdog log
and node registries, not just the gateway's `workers_ready`.

## Parameterize the next fleet

Record the supplied hostnames and addresses before submitting any job. Include
cluster/login, Slurm partition/GRES, GPU family and allocation size, local root,
base port, gateway-reachable origin, CPU/RAM limits, and any SSH tunnel mapping.
The following defaults are implemented; they do not select available nodes:

| Setting | Default / use |
|---|---|
| `H3_GPU_TYPE` | `H200`; set `H100` explicitly for H100 nodes |
| `H3_GPUS_PER_WORKER` | 2 on H200, 4 on H100; accepted values 2 or 4, divisible into the allocation |
| `CUDA_VISIBLE_DEVICES` | Slurm's assigned GPUs; never replace with a node-wide list. The supervisor passes each worker its pair's UUIDs |
| `H3_SERVING_MEMORY_FRACTION` | `0.95` on H200 (the `deploy_node.sh` default since 2026-11-05), unset elsewhere; `0` disables it. Caps PyTorch's pool after warmup (see [Worker crashes](#worker-crashes-restarts-and-the-watchdog)). Required with the SGLang request form on two-GPU H200 workers: the largest requests need 128.0 GiB, and an uncapped pool filled the GPU |
| `H3_WEIGHT_SHARDING` | `1` on H100 (the `deploy_node.sh` default since 2026-11-06), unset elsewhere; `0` disables it. Splits the text encoder's decoder layers and the DiT blocks across the worker's GPUs and gathers each block just before it runs (`h3_runtime/weight_sharding.py`). Required on 80 GB GPUs, where one rank's whole pipeline (about 129 GiB) does not fit |
| `H3_BASE_PORT` | 18080; one consecutive port per worker |
| `H3_DEPLOY_ROOT` | `/home/jeff/sol-h3-h200`; code, token, registry on the worker's cluster |
| `H3_LOCAL_ROOT` | `/raid/jeff`; override after checking the destination mount |
| `H3_VENV` | `$H3_LOCAL_ROOT/sol-h3-venv`; a prepared Python 3.12 service environment |
| `H3_CHECKPOINT_ROOT` | `$H3_LOCAL_ROOT/sol-h3-checkpoints`; existing model/adapter layout |
| `H3_BIND_HOST` | Node IP by default; `127.0.0.1` for SSH-forwarded workers |
| `H3_MIN_FREE_GIB` | 20; node staging/output reserve. Gateway has its own `--min-free-gib` |
| `H3_MAX_NUM_FRAMES` | Unset (the API maximum: 345 for T2V, 362 for Ref2VA). A lower 17n+5 value caps what the worker admits and advertises; the gateway then routes longer requests elsewhere |
| `H3_ATTENTION_BACKEND` | `sol`. `dense` runs dense attention only; used to measure the gate-fallback path's memory |
| `H3_ASYNC_PUBLICATION` | `0`: publish each MP4 before the next generation. `1`: publish in the background while the next video generates, one publication at a time ([Overlapped output publication](#overlapped-output-publication)). Recorded in the registry and reused by watchdog restarts |
| `H3_CODE_DIR` | `$H3_DEPLOY_ROOT/Sol-H3`. The service code this allocation runs; point it at an immutable release directory so later changes cannot reach running workers. Recorded in the registry and reused by watchdog restarts |
| `H3_ADAPTER_PROFILE` | The code directory's T2V default (`fasth3-dense-datafree`). One profile name from `adapter_profiles.json` for every worker, or a comma-separated list with one per worker in port order ([adapter profiles](README.md#adapter-profiles)). The adapter file must sit at the profile's `file` below `H3_CHECKPOINT_ROOT`. Recorded in the registry and reused by watchdog restarts. The SMD-E fleet uses `smd-e-8step` |
| `H3_GATE_FAILURE` | `dense`: run the numerical gate and use dense attention for the shapes it rejects. `off`: no gate, Sol attention for every shape (songyang's SMD-E service; the SMD-E fleet since 2026-11-21). Recorded in the registry and reused by watchdog restarts |

An eight-GPU H200 allocation gives four workers; eight H100 GPUs give two
four-GPU workers. They can coexist behind the same gateway, but they do not render the
same video for the same request and seed (2026-11-23, [below](#h100-workers-on-another-cluster)).
Keep a caller that needs reproducible outputs, such as an RL run, on one layout. CPU affinities are
split across the workers; encoder threads remain eight each. Each allocation
must have at least 32 logical CPUs. Do not run two allocations on overlapping
ports: the base port also selects a separate registry/runtime directory. Reusing
a port means reusing its local output directory, which is necessary for old job
records; never delete it as part of a code update.

H100 and H200 use the Hopper kernel path in this runtime. Whole-pipeline ranks do
not fit on 80 GB H100s (2026-10-28, see [below](#h100-workers-on-another-cluster)).
With `H3_WEIGHT_SHARDING=1`, each GPU of a four-GPU H100 worker holds 20.6 GiB of
block shards. Measured on 2026-11-06:
- 61.4 GiB allocated on the first request, before the AdaLN precompute frees
  `adaln_proj`;
- at most 46.9 GiB allocated and 52.6 GiB reserved afterwards, including 345-frame
  T2V and I2V requests.

Two-GPU H100 workers would not fit 345-frame requests even with sharding, so keep
four GPUs per worker on H100. Do not relax tolerances, or turn the gate off, to make a
failing deployment pass. `H3_GATE_FAILURE=off` is a fleet decision: the SMD-E fleet matches
songyang's service that way. It is not a repair.

The historical H200 environment tar contains absolute interpreter/shebang paths
for `/raid/jeff/sol-h3-venv` and shared Python. It is not a portable environment for
another cluster. Prepare a Python 3.12 environment at the destination path using
[the Sol-H3 setup](README.md#setup), install `requirements-service.txt`, verify
the CUDA/cuDNN stack, and populate `H3_CHECKPOINT_ROOT` with the checksummed model
and adapter. The launcher refuses to unpack that tar into another environment
path or onto H100. Previously inspected H100 nodes had no `/raid`; a proposed
`/var/tmp/jeff-sol-h3` must be capacity-checked and may be ephemeral. Do not assume
those earlier observations still describe the next nodes.

## Redeploy, validate, then admit

Run this procedure only when deployment is requested. Keep unrelated models and
allocations untouched; GPU idleness shown by `nvidia-smi` does not establish Slurm
ownership or availability.

1. Inspect the actual gateway endpoint pin, service/socket status, pool settings,
   pending jobs, and deployment inventory. Snapshot them under a new dated
   `deployment/redeploy-.../` directory. `deployment/jobs.json` records the
   desired state and the current job IDs. It is an operator inventory, not an
   automatic restart controller.
2. Allocate only the supplied, scheduler-available GPUs. Reserve nonoverlapping
   internal ports and outputs; verify the GPU family, CPU/RAM capacity, and
   writable storage. Add prospective worker origins to `excluded_workers` before
   launch, merging with the existing pool file. Keep other settings/exclusions.
3. Stage a versioned copy of this complete service directory, including
   `service_storage.py`, `storage_preflight.py`, and `deploy_node.sh`, with the
   model environment/weights. Preserve tokens, registries, job records, archives,
   and known-good source for rollback. Do not update files under a running worker
   that may lazily import them; drain its allocation before switching code.
4. If applying these gateway changes, first quiesce external POST callers, set the
   pool to admit no new work, and wait for submissions in progress to finish.
   Back up state, install code, and restart **only `h3-gateway.service`** while
   retaining `h3-gateway.socket`. Confirm the same address, token, and old downloads.
   Do not replace the whole pool file to undo the pause: restore its saved fields.
5. Submit the prepared workers. These are examples to adapt to the supplied
   cluster's partition, GRES, node names, CPU/memory, and wall-time limits:

   ```bash
   # On the H200 cluster, after exclusions and preflight:
   sbatch --partition=all --nodes=1 --ntasks=1 --cpus-per-task=160 --mem=1600G \
     --gres=gpu:nvidia_h200:8 --constraint=h200 --time=0 \
     --export=ALL,H3_GPU_TYPE=H200,H3_GPUS_PER_WORKER=2,H3_BASE_PORT=18080 \
     --nodelist=SUPPLIED_H200_NODE /home/jeff/sol-h3-h200/Sol-H3/deploy_node.sh

   # On the H100 cluster, with the environment/weights already prepared:
   export H3_DEPLOY_ROOT=/home/jeff/sol-h3-h100
   export H3_LOCAL_ROOT=/var/tmp/jeff-sol-h3
   export H3_GPU_TYPE=H100 H3_GPUS_PER_WORKER=4 H3_BASE_PORT=18080
   export H3_BIND_HOST=127.0.0.1
   sbatch --partition=SUPPLIED_PARTITION --nodes=1 --ntasks=1 \
     --cpus-per-task=SUPPLIED_CPUS --mem=SUPPLIED_MEMORY \
     --gres=SUPPLIED_EIGHT_H100_GRES --time=SUPPLIED_LIMIT \
     --export=ALL --nodelist=SUPPLIED_H100_NODE "$H3_DEPLOY_ROOT/Sol-H3/deploy_node.sh"
   ```

   Capture the returned job IDs and the expected endpoint-to-job mapping in the inventory.
   The launchers do not submit jobs themselves or automatically recreate cancelled
   jobs. A second allocation on the same H200 host can use base port 18082 when
   the first owns only 18080–18081; verify both ranges before submission.
6. Wait for each worker's `/healthz` to report ready after two warmups at each
   original duration. Match these against the plan: `slurm_job_id`, GPU family,
   group size, gate policy, `api` (version 2 and `num_frames.max`), and assigned
   GPU UUIDs. Check each worker log for its `SERVING_MEMORY_CAP` line.
   Exercise **every worker and every allocated GPU** with:
   - original-form 5-second and 10-second requests, including the previously
     gate-rejected prompt;
   - SGLang-form requests at 345 frames, at least one of them with a first frame.

   Validate the profile's forward count (eight for `smd-e-8step`), dimensions/FPS/audio,
   downloaded bytes/hashes, fallback counters, and no unexpected process restarts. Record
   timings after warmup. `validate.py` in `deployment/rollout-api-v2-20261105/` runs these
   checks (`workers` before admission, `gateway` after).
   If the pool serves a caller that needs the same video for the same request and seed, such
   as an RL run, also re-render some of its archived requests on the new workers and compare
   the decoded frames and audio with the archive (`parity/` in the GMI record
   `deployment/smd-e-h100-20261123/`). Admit only workers that match.
   For a change to the request contract or the decode, first rerun the test
   phases (`driver.py` in `deployment/api-v2-validation-20261105/`) on test workers
   behind a test gateway. H100 validation must include concurrent workers on the same node.
7. Remove only the validated endpoints from exclusions (or add them to an existing
   explicit `workers` allowlist). Do not clear a global pause or unrelated
   exclusions accidentally. Verify gateway capacity, then run a small authenticated
   batch through the **unchanged external URL**, checking route coverage and
   downloads. Under live traffic, caller jobs can fill the idle new workers before
   the batch arrives, so the batch lands on older workers. Then check the caller
   jobs on the new workers instead: `live_routes.py` in
   `deployment/scale-0048-0067-20261104/` compares each job's SHA-256 on the
   worker, in the gateway record, and in the archive. Test an old completed job
   while its worker is excluded. Start caller concurrency conservatively and
   increase using observed latency/rejections.
8. Record the final worker set, Slurm IDs, ports, code/environment versions, GPU
   UUIDs, storage observations, and validation results. Update `desired_state` to
   running only for this explicitly requested, validated deployment.

### H100 workers on another cluster

The gateway must reach each worker, and the worker must retain the same bearer
token. A registry on another cluster's `/home` is not automatically visible to the
H200 gateway. The H100 nodes are on the GMI cluster, whose login hosts
`utopai-m1` and `utopai-m2` run `sbatch`; its deployment root is `/home/jeff/sol-h3-h100`
with a copy of the same `deployment/token`.

GMI node addresses are public, so workers bind to loopback
(`H3_BIND_HOST=127.0.0.1`). The gateway host holds no credentials for the GMI
cluster, so the allocation opens the tunnel in reverse with Jeff's gateway login key,
`~/.ssh/id_ed25519_h200_agent` on the shared `/home` (the older `~/.ssh/gmi` is no longer
authorized there; checked 2026-11-23): gateway-host `127.0.0.1:28084`/`28085` → node
`127.0.0.1:18080`/`18081`. The tunnel runs in a restart loop inside the allocation and ends with it:

```bash
ssh -i ~/.ssh/id_ed25519_h200_agent -p 44222 -N -o BatchMode=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
  -R 127.0.0.1:28084:127.0.0.1:18080 -R 127.0.0.1:28085:127.0.0.1:18081 jeff@157.66.255.187
```

Use distinct gateway-local ports for every additional node. If a network drop
leaves the old session holding a port, the loop keeps failing with "remote port
forwarding failed"; stop that stale `sshd: jeff` session on the gateway host
(`ss -ltnp | grep 2808`) and the loop rebinds.

The 2026-10-28 deployment (`deployment/h100-004-20261028/` on the GMI cluster)
prepared the node this way:

- **Environment.** `build_venv.sh` built a Python 3.12.15 environment on the login
  host at the node's path, `/var/tmp/jeff-sol-h3/sol-h3-venv`, from the H200
  workers' exact package list. The login host has no `nvcc`, so the
  `cudnn-frontend` source build was replaced by the identical compiled package
  from the H200 environment. The resulting freeze matches H200. The archive
  `sol-h3-venv-h100.tar` and its SHA-256 sit beside the script.
- **Weights.** Downloaded from Hugging Face at the pinned model/adapter revisions
  into `deployment/staging/` and verified against the H200 manifest checksums.
  `deploy_node.sh` copies and re-verifies them on the node.
- **Launch.** `launch.sh` runs a node preflight (GPU family, idle GPUs, free
  ports, 250 GiB on `/var/tmp`, gateway SSH reachability), verifies and unpacks
  the environment if absent, starts the tunnel loop, then runs `deploy_node.sh`:

```bash
sbatch --partition=all --nodes=1 --ntasks=1 --cpus-per-task=160 --mem=1600G \
  --gres=gpu:nvidia_h100_80gb_hbm3:8 --constraint=h100 --time=0 --requeue \
  --job-name=h3-api-h100-004 --nodelist=gmicloud-loki-gpu-004 \
  --chdir=/home/jeff/sol-h3-h100/deployment/h100-004-20261028 \
  --output=/home/jeff/sol-h3-h100/deployment/h100-004-20261028/node-004-%j.log \
  /home/jeff/sol-h3-h100/deployment/h100-004-20261028/launch.sh
```

Submit it from a shell without an activated virtual environment, because
`sbatch` exports the caller's environment. `/var/tmp/jeff-sol-h3` holds the
environment, weights, caches, logs, and job outputs on node NVMe; it persists
across allocations but should not be assumed to survive node reimaging.

**Result: the model does not fit.** Preflight, environment, weight copy, and the
tunnel all worked, but both workers ran out of GPU memory in
`MiniMaxH3Inference.__init__` (`self.pipe.to(self.device)`) on all three
attempts; the supervisor disabled them and released the allocation after 16
minutes. Every rank holds the full pipeline (62 GiB text encoder plus 62 GiB
transformer in BF16, plus VAEs; an H200 rank peaked at 129 GiB allocated), and
context parallelism splits activations, not weights, so four GPUs per worker do
not help. The environment archive and verified weights from that attempt are still
used. gpu-004 was reimaged before 2026-11-06, so its node-local copies are gone.

**2026-11-06: sharded four-GPU workers fit.** `H3_WEIGHT_SHARDING=1` (the H100 default)
changes only how the weights are placed:
- **Load.** The DiT loads whole for the LoRA merge and the installs; the text encoder
  stays on the CPU until it is sharded.
- **Sharding.** Each rank keeps 1/4 of every DiT block and text-encoder decoder layer.
  A forward pre-hook all-gathers the next block on a separate NCCL group and stream.
  The values are copied, never transformed: `tests/test_weight_sharding.py` checks
  that the outputs equal the replicated ones bit for bit on 2 and 4 GPUs.
- **Replicated parts.** `adaln_proj` stays whole until the AdaLN precompute frees
  it. The VAEs, the token refiner and the text encoder's embeddings and vision tower
  stay whole too.
- **Dropped parts.** The text encoder keeps 51 of its 64 decoder layers and drops its
  LM head. MiniMax-H3 reads `hidden_states[50]`, which is unchanged; the test checks
  this too.

The fleet ran from `deployment/h100-fleet-20261106/` on the GMI cluster:
- `launch.sh` and `preflight.py` refuse a node outside `nodes.json`, a GPU with a
  volatile uncorrected ECC error or a pending or failed row remap, a busy GPU or port,
  and less than 250 GiB free on `/var/tmp`.
- `validate.py` runs on the node as an `srun --overlap` step against both workers at
  once.
- A fresh node is ready 11 minutes after submission, including the 136 GB weight copy.

Measured on gpu-004 with both workers running (processing time, through the MP4):

| Request | Time |
|---|---|
| 5 s, warm | 8.4 s |
| 10 s, warm | 18.3 s |
| 10 s, gate-rejected prompt (dense) | 33.8 s |
| 345-frame T2V / I2V, first use of the length | 42.2 s / 45.1 s |
| 9:16 5 s, first use of the shape | 21–22 s |

Each node's allocation owns its reverse tunnel. The tunnel starts only once
`tunnels-enabled` exists in the fleet directory. A flag created on the workstation can take
30–60 s to appear on a node (NFS lookup cache), so wait for `TUNNEL_ENABLED` in the tunnel log.
The gateway host's SSH key changed between 2026-11-05 and 2026-11-06. On 2026-11-23 the shared
`~/.ssh/known_hosts` held the current key (ED25519
`SHA256:j2Vpwb4vEKektYETD2dAPh9AZNK4ShPhQU6nBTB0Bb8`) and the tunnels started; accept a
different key only after its owner confirms it. Gateway ports:

| Node | Gateway port → node port |
|---|---|
| gpu-004 | 28084 → 18080, 28085 → 18081 |
| gpu-001 | 28086 → 18080, 28087 → 18081 |
| gpu-005 | 28088 → 18080, 28089 → 18081 |
| gpu-006 | 28090 → 18080, 28091 → 18081 |

To admit the workers:
1. Run `pool_h100.py exclude` on the gateway host. It adds the eight origins to both
   `additional_workers` and `excluded_workers`, keeping every other entry.
2. Create `tunnels-enabled`.
3. Validate each origin through its tunnel.
4. Run `pool_h100.py admit <origin>...`.

The H200 watchdog cannot reach the GMI cluster, so only `serve_node.py` restarts
these workers.

Merge gateway-reachable origins into `pool.json`'s `additional_workers` while
retaining automatic H200 discovery and current exclusions:

```json
{"additional_workers": ["http://127.0.0.1:28084", "http://127.0.0.1:28085"]}
```

This is a field to merge, not a replacement for the existing pool file. If
`workers` is present, it is the complete explicit allowlist and takes precedence;
`{"workers": []}` still means globally paused. Failed tunnel health removes those
workers from dispatch; it does not change the external URL. Preserve a tunnel
mapping until its accepted jobs have been archived, and drain it before remapping
that origin to another worker/node.

**2026-11-23: SMD-E on H100 renders different videos.** Three four-GPU SMD-E workers were
started to add capacity behind the H200 gateway during an RL run. The record is
`deployment/smd-e-h100-20261123/` on the GMI cluster.
- **Setup.**
  - The H200 release, copied to `/home/jeff/sol-h3-h100/releases/20261121-smd-e-11eeb3f94d12`
    (all 118 manifest hashes match), with `H3_ADAPTER_PROFILE=smd-e-8step` and `H3_GATE_FAILURE=off`.
  - The E file was staged from guian's copy on the GMI cluster and its SHA-256 checked.
  - gpu-001 ran two workers (Slurm 1267, gateway ports 28086–28087). gpu-005 ran one on its four
    free GPUs (Slurm 1268, port 28088). `preflight.py` reads each node's GPU count from `nodes.json`,
    so a partial node passes.
  - All three were ready 12 minutes after submission, from the cached environment and weights.
- **Reachability.** Through the tunnels, `/healthz` answered in 0.6–1.1 s, inside the gateway's 2 s
  probe limit. The origins were never added to `pool.json`.
- **Parity failed.** `parity/run_parity.py` re-rendered five of the RL run's archived requests on
  gpu-001 with the same seed: three `t2va` at 243–345 frames and two `fl2va` at 243 frames.
  `parity/compare_frames.py` compared the decoded videos:
  - Against the H200 video, mean frame PSNR was 18.0–23.2 dB for `t2va` and 28.5–30.5 dB for `fl2va`.
    The audio differed too (SNR 0.4–19.8 dB).
  - Rendering a request again on the same hardware gave 40.8 dB with bit-identical audio, on H200 and on
    H100 alike, so MP4 encoding was the only difference. H100 against H200 stayed at 19.45 dB.
  - So each layout is deterministic, but a four-GPU sharded H100 worker renders a different video
    than a two-GPU H200 worker for the same request and seed.
  - The cause was not investigated. The layouts differ in GPU, in Ulysses degree (4 against 2) and in
    weight sharding, which on its own is bitwise neutral (`tests/test_weight_sharding.py`).
  - Whether the H100 videos are as good is untested; that needs a judged A/B.
- **Speed.** H100 generation took 34–43% less time: 345 frames in 50–51 s against 88–89 s on H200,
  and 243 frames in 32–36 s against 50–56 s.
- **Outcome.** The RL run's operators required identical outputs, so the workers were not admitted.
  They were stopped at 04:02 UTC (`scancel 1267 1268`), and the operators chose to keep their runs on
  H200 only.
- **What remains.** The record, the release copy, the staged E file and the node caches.
  - `submissions.json` holds the sbatch commands; the workers are ready about 13 minutes after
    submission.
  - Admission is `tunnels-enabled`, then `pool_h100.py exclude` and `admit` on the gateway host.

**2026-11-26: admitted at the user's request.** The user asked for three H100 workers to add capacity for the
RL run `grpo-mixed-hydrogen-group8-16h100-20261124-s150-kl150-lr5e7-smd-cir` (GMI Slurm 1376, later 1467). They
were reminded of the parity result above and chose to admit them. The record is still
`deployment/smd-e-h100-20261123/` on the GMI cluster (`README.md`, `actions.log`).
- **Restart.**
  - The same release copy, `launch.sh` and `nodes.json`.
  - Slurm 1461 runs gpu-001's two workers (gateway ports 28086–28087). Slurm 1462 runs one worker on gpu-005's four
    free GPUs (port 28088).
  - Both have no time limit (`--time=0`).
  - Submitted at 05:49 UTC; the workers were ready at 05:54, because the node caches were warm.
- **Admission.**
  - `pool_h100.py exclude`, then `tunnels-enabled`.
  - Direct validation through the tunnels with `validate.py` from `deployment/add-048-20261124/`: 12 of 12
    checks passed.
  - `pool_h100.py admit` at 06:01:22 UTC, after the H200 watchdog's hourly run, which also writes `pool.json`.
  - The gateway then reported 27 workers on 60 GPUs.
- **Which renders came from H100.** Gateway records name the worker (`http://127.0.0.1:28086`–`28088`).
  - `h100_routed_jobs.py` in the record writes `h100-routed-jobs.json`: every job the three workers accepted, with
    the gateway job ID, which is the caller's `Idempotency-Key`.
  - It reads the nodes' own job records, so nobody needs to list the gateway's `jobs/` directory.
- **Production to 18:10 UTC.** 2,831 jobs: 2,814 succeeded, 17 queued or running, and none failed.
  - The first 23 were checked end to end: the same SHA-256 on the worker, in the gateway record and in the
    archive.
  - Processing took a median of 35 s at 243 frames, against 50–55 s on H200, and at most 65 s at 345 frames.
- **Tunnels.**
  - `/healthz` through a tunnel takes 0.6–1.2 s, against the gateway's 2 s probe limit. A worker therefore
    sometimes drops out of `ready` for a probe or two, and its running jobs continue.
  - Polls through the tunnels sometimes fail with "Server disconnected without sending a response" and are retried
    2 s later. Every affected job finished and was archived.
- **Stop.**
  1. Run `pool_h100.py exclude` on the gateway host.
  2. Keep the tunnels up until the gateway has archived the jobs these workers accepted (`jobs_pending`).
  3. Remove `tunnels-enabled`.
  4. Run `scancel 1461 1462` on the GMI cluster.

### Ref2VA workers

**Since 2026-11-28 the main gateway (:18080) serves `ref2va` too**, from its own workers: one URL and token for
`t2va`, `fl2va` and `ref2va` (video editing is `ref2va` with the source clip as a video reference).
- **Routing.** Each worker publishes its tasks in `/healthz`, and the gateway sends a request only to a worker
  that serves its task and length. SMD-E (T2V/I2V) and SMD Ref2VA workers share the pool without seeing each
  other's jobs.
- **Contract.** The top-level `/healthz` `api` stays the T2V/I2V contract (the verl RL's `check_unified_api` reads
  it before every submission: `num_frames` must be exactly 124–345). The Ref2VA contract is nested in
  `api.ref2va` with its own `workers`; `api.tasks` lists all three and `api.workers` counts every worker.
- **Restarts.** The gateway remembers which tasks each discovered worker served when it was last ready. A
  `ref2va` request while every Ref2VA worker restarts is a 503 (retry); it is a 422 only when no worker in the
  pool serves `ref2va` (all excluded or stopped), or right after a gateway restart before any came up.
- **Body limit.** The unit runs `gateway.py ... --max-body-mib 128`: Ref2VA bodies carry up to twelve base64
  references. A `t2va`/`fl2va` body is still at most the prompt and one 20 MiB image.
- **Layout (2026-11-28).** 8 SMD-E workers (2xH200) on 002/003, ports 18080-18083, and 8 SMD Ref2VA workers on
  005/006/023/048, ports 18090-18091: four H200s each, `H3_WEIGHT_SHARDING=1`, `H3_ATTENTION_BACKEND=dense`,
  release `20261124-ref2va-av-0ecc04708fcc`.
  - On the same requests they take 0.96-1.06 times the 4xH100 time and peak at 45-53 GiB per GPU.
  - They render the same videos as the H100 workers: 4 of 9 MP4s were byte-identical. The other 5 differed only
    in x264 GOPs, with audio bit-identical and frames after keyframes identical.
  - Two-GPU Ref2VA workers on H200 were not run. By estimate, unsharded ones would not fit video references, and
    sharded ones would take about twice as long per video.
- **Attention since 2026-12-03: `sol_bsa`** (Slurm 137–142, record `deployment/ref2va-solbsa-20261203/`). The
  launcher is the dense one with only `H3_ATTENTION_BACKEND=sol_bsa` changed.
  - **How it works.** Sol routes and the cuDNN BSA kernel computes.
    - Text and audio rows stay exact (sink `text_audio`).
    - Reference and target visual rows are routed sparsely from the first step and layer: 400 sparse and 0
      dense calls per rank per request.
    - Ulysses moves QKV as INT8 and outputs as FP8.
  - **Eval-200 A/B**, against the dense renders of the same exact requests at seed 42
    ([A/B report](evals/ref2va-solbsa-vs-dense-20261203/README.md)):
    - Speed: 0.63x the time (median 102 s vs 162 s; 0.56x for 15 s requests without a video reference).
    - Quality: two Gemini judges scored it equal (pooled 50.5% [45.1, 56.0]).
    - A different video for the same seed: median PSNR 19 dB, where dense on H200 vs H100 was >= 36 dB. Do not
      mix backends within one RL run or eval.
  - **Back to dense, per node:** exclude, wait for `queued` 0, `scancel`, resubmit with
    `launch-ref2va.sh 18090 4 1`, validate, admit.
- **Adapter since 2026-12-04: `smd-ref2va-4step`** (Slurm 143–148, record `deployment/ref2va-smd4-solbsa-20261204/`,
  release `20261204-ref2va-smd4-8689e2b37868`). It is the base release plus that profile in `adapter_profiles.json`,
  with `sol_bsa` and the other 12-03 settings unchanged.
  - **Speed.** 4 forwards (200 sparse calls per rank per request): 0.58x the 8-step time, or 0.37x dense.
  - **Quality.** Judged worse than 8-step on the eval-200: 39.1% [33.5, 44.9]; 42% on video edits, 36% on PAI
    ([A/B report](evals/ref2va-smd4-vs-smd8-solbsa-20261204/README.md)).
  - **Back to 8-step:** exclude, wait for `queued` 0, `scancel`, resubmit with the 12-03
    `launch-ref2va-solbsa.sh 18090 4 1`, validate, admit ([kit](ref2va_workers/README.md)).
- **Release since 03:25 UTC on 2026-12-04: `20261204-ref2va-res512-edf374807804`** (Slurm 150–155; 200–205 since
  19:47 UTC). It is the 4-step release plus opt-in 512-pixel output, enabled on the workers by
  `H3_EXPERIMENTAL_SHORT_EDGES=512,768`. It adds a new `h3_geometry.py` and changes `h3_request.py`, `serve.py`
  and `h3_runtime/engine.py`.
  - A request without `target.short_edge` renders at 768 as before, and the main gateway still rejects any other
    short edge. Only a private gateway sent 512: `h3-editing-lowres512-gateway` on 10.2.201.187:18081, now stopped.
  - Kit and record: `deployment/editing-lowres512-20261204/`. Its `ops.py` excludes, submits, waits for and admits
    a node. The code changes are not in this repository.
  - Node 003's job 151 hit NODE_FAIL at 06:26 UTC; its workers served outside Slurm until about 18:01.
  - From 18:00 to 19:52 UTC the nodes ran the [T2V/I2V 4-step workers](#t2vi2v-workers-with-smd-t2va-4-step).
- **Launch.** Record `deployment/unified-ref2va-20261128/` on the gateway host:
  - `stage_ref2va_node.py` builds the node's Ref2VA checkpoint root (`/var/tmp/jeff-sol-h3/sol-h3-checkpoints-ref2va`):
    `transformer_ref` from the Hub at MiniMax-H3 42ed227e and the pinned adapter, both checked against
    `manifest-ref2va.json` (the Hub's SHA-256 values), plus links to the node's T2V components. About 2.5 min
    and 63 GB per node.
  - `launch-ref2va.sh <base port> <GPUs per worker> <weight sharding>`, as an 8-GPU sbatch named
    `h3-ref2va-<node>-p18090` (the watchdog only restarts `h3-api-*` allocations; `serve_node.py` restarts
    crashed Ref2VA workers). Its `preflight-ref2va.py` is the SMD-E one for partial or full nodes and ports
    18090+, so the registry is `deployment/<host>-p18090/`, apart from the T2V one.
  - The release is the GMI Ref2VA release `releases/20261124-ref2va-av-0ecc04708fcc` (repo 239bfe5 worker code),
    copied byte for byte.
  - Exclude the new origins before launch, validate them directly (`validate_ref2va_workers.py`), then
    `pool_edit.py admit`.
  - The kit is also in this repo as byte-identical copies, both launchers and validators included:
    [ref2va_workers/](ref2va_workers/README.md).
  - Slurm can lose a running allocation at a NODE_FAIL while its workers keep serving. That kit's README says
    how to check for this and recover.

**Before 2026-11-28 (still launchable): a separate Ref2VA gateway on the GMI H100 nodes.** Ref2VA ran as its own
deployment, so nothing about it could reach the T2V/I2V gateway, its workers or its callers.

- **Root.** `/home/jeff/sol-h3-ref2va` on the GMI `/home`: its own `deployment/token`, registry
  (`deployment/<node>-p<port>/node.json`), gateway state (`gateway/`), releases and records.
  - **How to launch.** `LAUNCH.md` there covers the gateway, the workers, the check and the stop for the current
    release.
  - **Records.** `deployment/ref2va-smd-20261123/` is the first deploy and its validation.
    `deployment/ref2va-av-20261124/` is the current release's gateway and first worker.
    `deployment/ref2va-scale-20261125/` adds more workers.
- **Worker.** A Ref2VA-only adapter profile makes a Ref2VA worker: `H3_ADAPTER_PROFILE=smd-ref2va-8step`
  selects the task, `transformer_ref`, eight forwards with SMD's shortened last step, and the 512-pixel
  reference short edge the adapter was trained at. It runs on four H100s with sharded weights and
  `H3_ATTENTION_BACKEND=dense` (SMD's own sampler is dense; Sol BSA was never validated for Ref2VA on
  SM90). Port 18090 on loopback, so its outputs stay apart from the T2V workers' `sol-h3-service/18080`.
- **Checkpoints.** `H3_CHECKPOINT_ROOT=/var/tmp/jeff-sol-h3/sol-h3-checkpoints-ref2va` holds
  `MiniMax-H3/transformer_ref` (copied and checked against the Hub's SHA-256 values, identical at
  42ed227e and SMD's 939557dc), symlinks to the node's cached T2V components, and the adapter. The T2V
  checkpoint root is not modified. `stage_node.py` in the record builds it in about 4 minutes.
- **Gateway.** `gateway.py` from the same release runs inside the worker's allocation on
  `127.0.0.1:18095`, with `--registry /home/jeff/sol-h3-ref2va/deployment` and `--max-body-mib 128` (twelve
  references). GMI node addresses are public,
  so nothing listens beyond loopback: callers reach it from a step in the allocation
  (`srun --overlap --jobid <job>`) or through an SSH forward to the node. It stops with the allocation; its
  jobs and videos stay in `gateway/` for the next start.
- **Contract.** Its `/healthz` lists `api.tasks: ["ref2va"]`, the reference types and limits, and 107–362
  frames (4–15 s; a Ref2VA worker defaults `--max-num-frames` to 362, a T2V worker to 345). A `t2va`,
  `fl2va` or legacy request gets a 422 there ([API](API.md#ref2va)).
  The worker decodes every video and audio reference with PyAV at admission (lengths, streams, channels,
  shape), so a bad reference is a 422 rather than a failed job.

### T2V/I2V workers with SMD T2VA 4-step

**2026-12-04, 18:14–19:46 UTC; stopped since.** For a verl renderer study, 23 two-GPU workers on the six H200
nodes (Slurm 188–193) rendered `t2va` and `fl2va` with SMD's 4-step student instead of SMD-E 8-step, behind a
private gateway. Kit and runbook: [t2va_smd4_workers/](t2va_smd4_workers/README.md); record
`deployment/t2va-smd4-20261204/`.
- **Adapter `smd-t2va-4step`.** `zjwfufu/SMD-MiniMax-H3-T2VA-4step` at `0600ee38` (`smd_lora.safetensors`, SHA-256
  `c3c9a24d...`). SMD-E post-trains the 8-step sibling for visual diversity; there is no E at 4 steps.
  - 4 forwards, the last at half size, shifts 12/3.
  - I2V uses the base model's first-frame conditioning, as with SMD-E.
- **Release `20261204-t2va-smd4-0ac1ca7c546e`.** The Ref2VA pool's res512 release with this profile added and
  nothing else. Requests without `target.short_edge` render at 768, as in production.
- **Workers.** The SMD-E fleet's settings: two H200s each, ports 18080–18083, Sol attention, gate off, async
  publication.
  - `launch.sh` first restores the T2V transformer from staging, since the 11-28 rollout deleted it (2.0–3.2 min
    per node). All workers were ready within 9 minutes of submission.
  - 048:18083 ran `smd-e-8step` for a parity check and was never routed.
- **Gateway.** User units `h3-t2va-smd4-gateway` on 10.2.201.187:18082 run the release's `gateway.py` with the
  production token. Its registry, state and pool are under `/home/jeff/sol-h3-h200/t2va-smd4-20261204/`. The main
  pool excludes the nodes' ports 18080–18083.
- **Engine parity.** On this release, SMD-E 8-step re-rendered 8 requests from the RL run's training.
  - 4 MP4s were byte-identical to the training videos.
  - The other 4 were at 37.9–42.1 dB PSNR with bit-identical audio, as for a same-hardware rerun.
  - So the 4-step workers differ from the training renderer only by the adapter.
- **Speed.** On 2,048 training requests: 0.68x SMD-E's generation time for the same request (median 35.4 s vs
  51.2 s; T2V 0.69x, I2V 0.67x).
  - Only the forwards halve. Text encoding, VAE decode, audio and muxing stay: about 20 s of the median request.
- **Reward signal.** 256 GRPO groups from RL jobs 1376/1467, the run behind the served rewriter checkpoint, were
  re-rendered and judged as in training.
  - The group's update points the same way as under SMD-E in 84% of groups (chance 50%).
  - Training's best rollout scores above its worst in 84%.
  - Within-group Spearman is 0.39; the same videos judged twice give 0.87.
  - The user kept this arm and stopped a 512-pixel one. The study is
    `/home/jeff/rl-benchmarks/t2v-i2v-renderer-rank-1467-20261204/` on the verl host.
- **Training on it** optimizes a proxy of SMD-E, which renders in production (songyang's service on 035/067). Only
  an RL run would measure the cost.
- **Back to Ref2VA** took 6 minutes with `restore_ref2va.sh`. It cancels the jobs, deletes the restored
  transformer, resubmits the res512 workers, smoke-renders all 12 at 512 and 768, then admits them.

## Drain, stop, rollback

Exclude the affected endpoints, stop direct callers, and wait for every accepted
gateway job on them to be failed or `video_cached: true`, with no pending metadata
writes. Also verify each worker has `active_job: null`, `queued: 0`, and no pending
writes; workers with overlapped publication report all of this as `drained: true`,
which also covers a publication still in progress. Worker success alone is not
enough: the gateway must also have archived the video. If storage is impaired,
inspect in-memory health as well as disk records; an old on-disk status is not
sufficient evidence of a completed drain. The supervisor gives a worker 15 s after
SIGTERM, so a stop never drains a queue by itself.

Cancel only the recorded H3 job IDs with `scancel`. Retain output directories,
tokens, gateway state, and exclusions. Confirm allocations are gone, the GPU
processes are gone, and unrelated workloads are unaffected. Set the operator
inventory to stopped and retain stop evidence. Keep the gateway/socket serving
old jobs; zero-worker health returning 503 is expected.

For rollback, exclude and drain only changed workers, restore their known-good
code/environment, and rerun the validation before admitting them. Restore gateway
code under the same socket and state directory; never roll its job database back
over newer accepted records. A forced stop can interrupt requests and must be
recorded as such. There is no automatic redeploy/requeue loop after intentional
cancellation.

## Roll out overlapped publication

This procedure comes from the r3 handover
(`/home/jeff/reports/grpo-r3-efficiency-20261109/SANA_WORKER_HANDOVER.rst`). The
gateway, its URL, token, job records, and archives stay untouched, and the gateway
is not restarted.

**2026-11-09 deployment** (`deployment/async-publication-20261109/`, with its README
and `actions.log`):
1. Node 006 was the canary. It ran the encoder equivalence test, then the release in
   synchronous mode (job 24).
2. The user asked to redeploy every worker without finishing the paired benchmark
   (step 5). So 006 was relaunched with overlap (job 25), validated, and checked for
   back-to-back overlap.
3. 002, 003, 005, 023, and 035 were then replaced together (jobs 26–30). At the
   user's request, 035 was freed again before validation. The other four were
   validated directly and through the gateway, then admitted. On 2026-11-10, 035 came
   back on the same release (Slurm 37) and was validated and admitted.

The steps below are the full procedure; use them for the next rollout.
Replace one allocation (four workers) at a time.

1. **Reconcile and snapshot.** In a new `deployment/async-publication-<date>/`, save
   `jobs.json`, `gateway/pool.json`, `gateway/endpoint.json`, `squeue -u jeff`, every
   `deployment/dc02-gpu-*/node.json`, each worker's `/healthz`, the watchdog files and
   units, and the SHA-256 of every file in the live `Sol-H3/`. The live workers run
   `3718c71`. This release also carries `0cdeb00` (H100 weight sharding, inactive on
   H200 because `H3_WEIGHT_SHARDING` is unset there) and the watchdog and
   documentation changes since; record these differences in the evidence.
2. **Stage an immutable release.** Copy the complete `Sol-H3/` of the released
   commit, record its digest, and make it read-only:

   ```bash
   R=/home/jeff/sol-h3-h200/releases/<date>-async-publication-<commit>/Sol-H3
   mkdir -p "$R" && rsync -a --exclude __pycache__ <released Sol-H3>/ "$R/"
   (cd "$R" && python3 -c 'import service_storage as s; print(s.source_digest("."))') > "$R/../source_sha256"
   chmod -R a-w "$(dirname "$R")"
   ```

   Leave the shared `Sol-H3/` alone: running allocations import from it. Install the
   new `watchdog.py`, `run-worker.sh`, and `env_check.py` (see the watchdog section)
   and run `watchdog.py --dry-run`; allocations without launch settings restart as
   before.
3. **Drain the canary.** Pick one node. Merge its four origins into
   `excluded_workers`, keeping every other entry, and stop direct submissions to
   them. The exclusion also keeps the watchdog away. Wait for the
   [drain](#drain-stop-rollback): every gateway job on those workers failed or
   `video_cached: true`, and each worker idle (`drained: true` once it runs this
   release). Then `scancel` only that node's job.
4. **Relaunch it synchronously.** While the node is free, run
   `python -m pytest -q tests/test_encoder_equivalence.py` from the release in a
   short one-GPU job there: the background path must decode to the same frames and
   audio as the synchronous one. Reuse the fleet's `launch.sh` and `preflight.py`
   (`deployment/fleet-32-dc02-20261107/`) in the new directory, exporting
   `H3_CODE_DIR=$R` and `H3_ASYNC_PUBLICATION=0` and running
   `$H3_CODE_DIR/deploy_node.sh`. Keep the `/var/tmp/jeff-sol-h3` local root, the
   bond0 `H3_BIND_HOST`, ports 18080–18083, the job name `h3-api-<node>-p18080`, and
   the sbatch shape. When the workers are ready, check each `/healthz`
   (`publication_mode`, `release.source_sha256`, `slurm_job_id`), the
   `SERVING_MEMORY_CAP` lines, `env_check.py`, and direct validation
   (`validate.py workers` for the four origins).
5. **Benchmark both modes.** With the origins still excluded, run
   `publication_benchmark.py run` against the four workers: a manifest of at least
   64 requests covering the production mix of tasks, lengths, aspect ratios, and long
   prompts; `--inflight 2`; one warm pass. Repeat with `--inflight 1`, the case with
   no waiting request. Sample GPU utilization and memory on the node meanwhile with
   `monitor_gpu.py` from `finish-20261108/test-suite/`, as an `srun --overlap` step.
   Then drain, `scancel`, relaunch with
   `H3_ASYNC_PUBLICATION=1`, validate, and run the same benchmarks.
   `publication_benchmark.py compare SYNC_DIR ASYNC_DIR` gives the comparison.
   Proceed only if all of these hold:
   - `throughput_ratio` is above 1 in repeated runs; rerun both modes while the
     difference is within run-to-run noise;
   - p50 and p95 end-to-end latency are not materially worse, and nothing failed;
   - `gate_fallback_jobs` match between the runs, or the comparison measures the
     numerical gate instead of publication;
   - the trace shows the overlap (`visible_before_next_gpu_finished` above 0) and
     `max_publishing_jobs` is at most 1;
   - RSS, pinned memory, and load stay flat on all four workers of the node.

   Otherwise return the canary to `H3_ASYNC_PUBLICATION=0`.
6. **Admit the canary.** Remove only its four origins from `excluded_workers`. Run a
   small gateway batch and an old-result download through the unchanged URL, and
   record each worker's `release` and `publication_mode`.
7. **Roll the other seven allocations**, one at a time, through steps 3, 4 (in the
   validated mode), and 6; the benchmark runs only on the canary. For the final
   check, adapt `finish-20261108/test-suite/run_suite.py` in a new evidence
   directory. It hardcodes 32 workers, reads Slurm IDs from `jobs.json`, and resumes
   from `suite-summary.json`, so never reuse a completed summary.
8. **Finish.** Run the full API, media, and route validation and the 64-client mixed
   stress test. Inspect every GPU, restart counts, storage backlog, `publishing_jobs`,
   and watchdog parity. Update `jobs.json`, this document, and the README with the
   release, mode, job IDs, and measurements.

**Rollback** uses the same exclusion and drain. Relaunch the allocation with
`H3_ASYNC_PUBLICATION=0` on the same release, or with
`H3_CODE_DIR=/home/jeff/sol-h3-h200/Sol-H3` for the previous code; then validate and
readmit it. Never restore an older gateway job database, and keep each worker's
output directory.

## Local verification before rollout

With the gateway/service HTTP dependencies and pytest installed, run from the
repository root (no GPU or Slurm allocation required):

```bash
python -m pytest -q models/minimax_h3/Sol-H3/tests/
bash -n models/minimax_h3/Sol-H3/deploy_node.sh
bash -n models/minimax_h3/Sol-H3/watchdog/run-worker.sh
```

The tests inject ENOSPC/EIO/quota/read-only failures, exercise admission versus
post-acceptance recovery, archive retries, registry isolation, bounded discovery
grace, explicit pauses, and disjoint H100/H200 launch groups. They also cover
repeated, concurrent, and conflicting keys; a lost acceptance response before and
after a gateway restart; refused connections; worker loss; and exclusion of
workers without job ID support. `test_request.py` covers the SGLang form:
- tasks and canvases, checked against Diffusers' own function when it is installed;
- every frame count;
- base64 images and their limits;
- rejected fields.

`test_output_publication.py` covers overlapped publication with a fake encoder and
gated generation:
- the next video generates while the previous one publishes and downloads;
- one publication slot, and frames never reused while an encoder holds them;
- per-job metadata, idempotency keys in every state, and queue capacity;
- injected `ENOSPC`, `EDQUOT`, `EIO`, and read-only failures in the encoder, fsync,
  rename, and record write;
- fatal encoder, media, and staging errors, the same collective order on 2 and 4
  thread ranks, and a bounded shutdown that a late result cannot undo;
- a real two-rank `torchrun` run in which both ranks fail while a publication is
  still finishing: the publication must succeed;
- restarts after a real SIGKILL during encoding, after the rename, and during a
  record write.

`test_launch.py` covers the flag and `H3_ASYNC_PUBLICATION`, the supervisor's mode
and code directory, the watchdog's restart arguments, and `run-worker.sh` parity.
`test_gateway.py` runs overlapped workers beside old ones through the unchanged
gateway.

The suite has 196 cases on 2026-11-09 (186 run without a GPU). The large GPU case in
`test_lora_fusion.py` is skipped unless `H3_RUN_LARGE_GPU_TESTS=1`;
`test_encoder_equivalence.py` needs one free GPU (rollout step 4). Threads stand in
for ranks and a fake for the encoder; they do not replace the live distributed GPU
validation in the redeployment procedure.
