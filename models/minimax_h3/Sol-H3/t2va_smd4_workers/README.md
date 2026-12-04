# H200 T2V/I2V workers with the SMD T2VA 4-step student

This is the launch kit for the T2V/I2V workers that rendered with **SMD-MiniMax-H3-T2VA-4step** (adapter profile
`smd-t2va-4step`) on 2026-12-04 ([DEPLOYMENT.md](../DEPLOYMENT.md#t2vi2v-workers-with-smd-t2va-4-step)).
- **Why.** A verl study asked whether the 4-step student gives GRPO the same T2V/I2V reward signal as SMD-E 8-step.
  SMD-E is the renderer of the RL run that produced the served rewriter checkpoint.
- **What ran.** 23 two-GPU workers on the six H200 nodes, Slurm 188–193, behind a private gateway, from 18:14 to
  19:46 UTC. Then the nodes went back to the Ref2VA workers.

Every file is a copy of what ran from the record `/home/jeff/sol-h3-h200/deployment/t2va-smd4-20261204/` on the
gateway host. The one exception is a corrected docstring in `restore_transformer.py`: it said the stagger is job id
mod 14; the code takes it mod 16, the number of files. The record also holds:
- `actions.log`;
- the preflight reports and Slurm logs;
- `ops-exclude.log` and `orphan-stop-003.log`;
- the restore smoke results (`ref2va-restore-smoke.json`).

## Files

| File | What it does |
|---|---|
| `build_release.py` | Builds release `20261204-t2va-smd4-0ac1ca7c546e`: a copy of `20261204-ref2va-res512-edf374807804` with one entry, `smd-t2va-4step`, added to `adapter_profiles.json`. It checks the base release against its manifest, loads the new profile with the release's own `adapters.py` and checks the staged LoRA's SHA-256. It installs the tree read-only with `manifest.sha256`, `release.json` and `test-evidence.txt`. |
| `launch.sh` | sbatch entry: `launch.sh <release Sol-H3> [profile, or one per worker]`. Four two-GPU workers per node on ports 18080–18083 with the SMD-E fleet's settings (below). It runs `preflight.py` and `restore_transformer.py`, copies the LoRA next to MiniMax-H3, then execs the release's `deploy_node.sh`. |
| `preflight.py` | The SMD-E fleet preflight, limited to the six Ref2VA-pool nodes. It checks the hostname, the bind address, eight healthy idle H200s, free ports, a writable record and the local job records, and writes `preflight-<host>-<job>.json` to the record. |
| `restore_transformer.py` | Copies `MiniMax-H3/transformer` (the T2V/I2V DiT: 61.7 GiB, 14 shards plus config and index) from `deployment/staging/` into the node's checkpoint root. It hashes while copying and installs only when every file matches. It does nothing if the transformer is there. Took 2.0–3.2 min per node. |
| `submit_jobs.sh` | Submits the six allocations, named `h3-t2va4-<node>`. Node 048 ran `smd-e-8step` on its fourth worker (port 18083) for the engine parity check. |
| `h3-t2va-smd4-gateway.service`, `.socket` | The private gateway: the release's `gateway.py` on 10.2.201.187:18082. It has its own registry, state and pool under `/home/jeff/sol-h3-h200/t2va-smd4-20261204/`, and uses the production token. Installed as user units on the gateway host, now disabled. |
| `pool.json` | The private gateway's allowlist: the 23 4-step workers. 048:18083 is not routed. |
| `check_workers.py` | Reads every worker's `/healthz` and prints profile, forwards, attention, short edges, release and status as JSON. |
| `convert_nodes.sh` | Moved the six nodes from the Ref2VA workers to these workers: exclude, drain check, checked `scancel`, `sbatch`. |
| `restore_ref2va.sh`, `smoke_ref2va.py` | Put the nodes back on the Ref2VA workers ([below](#back-to-ref2va)). |

## The adapter and the release

- **Adapter.** `zjwfufu/SMD-MiniMax-H3-T2VA-4step` at `0600ee3892c73174ffded6bfd2268efcbd3afb7c`.
  - The file is `smd_lora.safetensors`: 1,383,677,792 bytes, SHA-256
    `c3c9a24d76eaa2a3baf7f2c50d05e89a9d9840ae04a69c4fc96a204b450b20ea`, rank and alpha 128.
  - SMD's 4-step student for text-to-video with audio. SMD-E is the 8-step sibling, post-trained for visual
    diversity; there is no E at 4 steps.
  - Sampling: 4 forwards with the last step half size (pre-shift grid 1, .714, .429, .143, 0), video and audio
    shifts 12 and 3.
  - I2V uses the base model's first-frame conditioning, as with SMD-E.
- **Profile.** `../adapter_profiles.json` here is byte-identical to the release's. The release did not update its
  `tests/test_adapter_profiles.py`, so its copy of that test fails on the new profile; this repo's expects it.
- **Release lineage.** All on the gateway host under `/home/jeff/sol-h3-h200/releases/`:
  1. `20261124-ref2va-av-0ecc04708fcc`: the Ref2VA release (repo 239bfe5 worker code).
  2. `20261204-ref2va-smd4-8689e2b37868`: plus `smd-ref2va-4step` ([Ref2VA kit](../ref2va_workers/README.md)).
  3. `20261204-ref2va-res512-edf374807804`: plus opt-in 512-pixel output for a private Ref2VA gateway.
     - It adds a new `h3_geometry.py` and changes `h3_request.py`, `serve.py` and `h3_runtime/engine.py`.
     - Built from `/home/jeff/rl-benchmarks/editing-signal-s80-g4-smd4-solbsa-20261204/experiments/lowres512/Sol-H3`.
     - Those changes are not in this repository.
  4. `20261204-t2va-smd4-0ac1ca7c546e`: plus `smd-t2va-4step`.
  - A request without `target.short_edge` renders at 768, as in production. That is how the study's 4-step arm
    rendered.
- **Engine parity.** 048:18083 ran SMD-E 8-step on this release and re-rendered 8 requests from the RL run's
  training.
  - 4 MP4s were byte-identical to the training videos.
  - The other 4 averaged 37.9–42.1 dB PSNR with bit-identical audio, the level of a same-hardware rerun.
  - So this code renders T2V/I2V like the training release, `20261121-smd-e-11eeb3f94d12`.

## Worker settings

`launch.sh` sets the SMD-E fleet's settings (`deployment/smd-e-20261121/launch.sh`):
- `H3_GPU_TYPE=H200`, `H3_GPUS_PER_WORKER=2`, `H3_BASE_PORT=18080`;
- Sol attention with `H3_GATE_FAILURE=off`, and `H3_ASYNC_PUBLICATION=1`;
- the local root `/var/tmp/jeff-sol-h3` and the production registry root `/home/jeff/sol-h3-h200`.

Two settings are added:
- `H3_ADAPTER_PROFILE=smd-t2va-4step`;
- `H3_EXPERIMENTAL_SHORT_EDGES=512,768` for the study's 512 arm. That arm was stopped, so the 4-step arm does not
  need this setting.

The workers register in the production registry, but the production pool excludes the six nodes' ports
18080–18083 (all 24 origins). Only the private gateway routes to them.

## Deploy

These steps ran on 2026-12-04. They take the six nodes that make up the whole H200 fleet: while these workers run,
production `ref2va` has no workers and gets a 422.

1. **Stage the LoRA once** on the gateway host. It is still in staging.

   ```bash
   D=/home/jeff/sol-h3-h200/deployment/staging/sol-h3-checkpoints/SMD-MiniMax-H3-T2VA-4step; mkdir -p $D
   curl -sS -L --fail -o $D/smd_lora.safetensors.partial \
     https://huggingface.co/zjwfufu/SMD-MiniMax-H3-T2VA-4step/resolve/0600ee3892c73174ffded6bfd2268efcbd3afb7c/smd_lora.safetensors
   sha256sum $D/smd_lora.safetensors.partial    # c3c9a24d...; 1,383,677,792 bytes
   mv $D/smd_lora.safetensors.partial $D/smd_lora.safetensors
   ```

   `download_checkpoints.py --adapter-profile smd-t2va-4step` fetches and checks the same file.
2. **Build the release** with `python3 build_release.py`. It is still installed, read-only.
3. **Free the nodes.** `convert_nodes.sh` did this:
   - exclude the 12 Ref2VA workers with the res512 kit's `ops.py exclude-production` and `exclude-private`;
   - confirm three times that every worker is idle and both Ref2VA gateways have `jobs_pending` 0 and
     `pending_writes` 0;
   - `scancel` each job after checking its name, user and node.
   - It stopped at node 003, whose job had hit NODE_FAIL ([below](#what-went-wrong-on-2026-12-04)). The record's
     `convert_rest.sh` and `convert_final.sh` did the rest.
4. **Submit** with `submit_jobs.sh`, about a minute after the `scancel`. To skip the parity worker, give 048 four
   `smd-t2va-4step`.
5. **Start the gateway.** Install the units in `~/.config/systemd/user/` (the copies there are unchanged), then
   `systemctl --user enable --now h3-t2va-smd4-gateway.socket`. Callers use `http://10.2.201.187:18082` with the
   production token.
6. **Check.** Run `python3 check_workers.py /home/jeff/sol-h3-h200/t2va-smd4-20261204/gateway/pool.json`.
   - Each worker must report `smd-t2va-4step`, 4 forwards and `.../20261204-t2va-smd4-0ac1ca7c546e/Sol-H3`.
   - Each job record must report `transformer_forwards` 4.
   - On 12-04 all 24 workers (23 4-step, 1 SMD-E parity) were ready by 18:23 UTC, within 9 minutes of
     submission, the restore included.

## Results (verl renderer study)

`/home/jeff/rl-benchmarks/t2v-i2v-renderer-rank-1467-20261204/README.md` on the verl host has the full study.
- **Setup.** 256 GRPO groups (128 T2V, 128 I2V) from the RL run behind the served checkpoint (jobs 1376 and 1467),
  2,048 renders. Each was re-rendered from its exact training request and judged as in training.
- **Speed.** 0.68x SMD-E's generation time for the same request: median 35.4 s vs 51.2 s; T2V 0.69x, I2V 0.67x.
  Only the 8 forwards become 4. Text encoding, VAE decode, audio and muxing stay, about 20 s of the median request.
- **Reward signal.** The group's GRPO update pointed the same way as under SMD-E in 84% of groups (chance 50%).
  Training's best rollout scored above its worst in 84%. The within-group Spearman was 0.39, where the same videos
  judged twice give 0.87.
- **Decision.** The user kept the 4-step arm ("just use B") and stopped the 512 arm.
- **Caveat.** An RL run trained on it optimizes a proxy of SMD-E, while production serving uses SMD-E.

## Back to Ref2VA

`restore_ref2va.sh` ran from 19:46 to 19:52 UTC on 12-04:
1. It checks that the private gateway is idle.
2. It cancels Slurm 188–193, each checked by name and user.
3. On each node it waits until no worker process remains, then deletes the restored transformer: 62 GB, which put
   the nodes back to 88 GB free (048: 100 GB).
4. It resubmits the Ref2VA workers with the res512 kit's `ops.py submit-new` (Slurm 200–205) and waits for them.
5. It renders a fresh smoke on all 12 workers at 512 and 768 (`smoke_ref2va.py`). All 24 passed with 4 forwards.
6. Only after that does it admit each node to production with that kit's validation evidence.

Then stop the private gateway:

```bash
systemctl --user disable --now h3-t2va-smd4-gateway.socket h3-t2va-smd4-gateway.service
```

## What went wrong on 2026-12-04

- **No T2V transformer on the nodes.** The 11-28 Ref2VA rollout had deleted it (DEPLOYMENT.md, state on
  2026-11-30), so the first workers (Slurm 158–163) could not load. `launch.sh` now restores it first.
- **Ports held after `scancel`.** Jobs 164–169, submitted 40 s after cancelling 158–163, failed preflight because
  ports 18080–18083 were still bound. Wait about a minute after `scancel`.
- **MooseFS EIO.** The first restore (176–181) read with 8 threads on each of the six nodes, all starting on the
  same shards, and got EIO on two of them. Every chunk had two healthy copies, so the cause was load, not damage.
  - `restore_transformer.py` now uses 3 threads and starts each node at a different file.
  - It retries a failed 16 MiB block up to 8 times and a file up to 3 times.
- **A NODE_FAIL orphan on 003.** Its res512 job (151) hit NODE_FAIL at 06:26 UTC, and the workers kept serving
  outside Slurm. `convert_nodes.sh` stopped there, because its job check failed closed.
  - A short allocation on the node stopped them with SIGTERM to `serve_node.py`.
  - Its `pkill -f` pattern also matched its own step's command line and ended that step. Match by PID, or with a
    bracket such as `[s]erve_node.py`.
