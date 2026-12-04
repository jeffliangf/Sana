# H200 Ref2VA workers

This is the launch kit for the SMD-MiniMax-H3-Ref2VA workers (8-step until 2026-12-04, 4-step since) that serve
`ref2va` behind the main H200 gateway
(:18080) ([DEPLOYMENT.md](../DEPLOYMENT.md#ref2va-workers)). Every file is a byte-identical copy of what ran.

The live copies are three deployment records under `/home/jeff/sol-h3-h200/deployment/` on the gateway host. Each
record also holds its `actions.log`, preflight reports, Slurm logs, validation results and pool snapshots.

| Record | Renderer | Dates | Slurm |
|---|---|---|---|
| `unified-ref2va-20261128/` | 8-step, dense | 2026-11-28 to 12-03 | 110–115 |
| `ref2va-solbsa-20261203/` | 8-step, `sol_bsa` | 2026-12-03 to 12-04 | 137–142 |
| `ref2va-smd4-solbsa-20261204/` | 4-step, `sol_bsa` | 2026-12-04, 00:19–03:36 UTC | 143–148 |

Since 03:25 UTC on 2026-12-04 the workers run release `20261204-ref2va-res512-edf374807804`, the same renderer
plus opt-in 512-pixel output. It comes from another kit, `editing-lowres512-20261204/`, which is not in this repo:
Slurm 150–155, then 200–205. From 18:00 to 19:52 UTC the [T2V/I2V 4-step study](../t2va_smd4_workers/README.md)
borrowed the nodes.

## Files

| File | From | What it does |
|---|---|---|
| `stage_ref2va_node.py` + `manifest-ref2va.json` | 2026-11-28 | Builds a node's checkpoint root, `/var/tmp/jeff-sol-h3/sol-h3-checkpoints-ref2va` (about 2.5 min and 63 GB per node). It downloads `transformer_ref` and the pinned SMD Ref2VA LoRA from Hugging Face, checks both against the manifest's Hub hashes, and links the node's other MiniMax-H3 components. Run it on the node with the worker venv: `python -I stage_ref2va_node.py manifest-ref2va.json`. |
| `launch-ref2va.sh` | 2026-11-28 | sbatch entry for dense attention: `launch-ref2va.sh <base port 18090+> <GPUs per worker 2\|4> <weight sharding 0\|1>`. |
| `launch-ref2va-solbsa.sh` | 2026-12-03 | The same with one functional change, `H3_ATTENTION_BACKEND=sol_bsa`. |
| `launch-ref2va-smd4-solbsa.sh` | 2026-12-04 | `launch-ref2va-solbsa.sh` with profile `smd-ref2va-4step` and release `20261204-ref2va-smd4-8689e2b37868`. It was the launcher until 03:36 UTC on 2026-12-04. |
| `preflight-ref2va.py` | 2026-11-28 | Runs first in each allocation. Checks: hostname allowlist, bond0 address, healthy idle GPUs, free ports, the prepared checkpoint root, local job records. Refuses to start otherwise and writes `preflight-<host>-<job>.json` next to itself. |
| `validate_ref2va_workers.py` | 2026-11-28 | Direct check before admission. Every worker renders a 5 s image request; the first two also render a video+audio one. Each output must be a 1344×768, 124-frame MP4 of the reported size. |
| `validate_solbsa_workers.py` | 2026-12-03 | The same check, plus every rank must report an attention record and no gate fallback. |
| `validate_smd4_workers.py` | 2026-12-04 | The `sol_bsa` check, plus each `/healthz` must report `smd-ref2va-4step`, 4 forwards, `sol_bsa`, gate off and the 4-step release, and each job 4 forwards with no dense call on any rank. Usage: `<out.json> <video job id> <release code dir> <origin>...`. |
| `stage_smd4_lora.py` | 2026-12-04 | Downloads the pinned 4-step LoRA into a node's Ref2VA root next to the 8-step one and checks size and SHA-256 (about 10 s per node). |
| `preflight-ref2va-smd4.py` | 2026-12-04 | `preflight-ref2va.py` requiring the 4-step LoRA instead of the 8-step one. The 12-04 record holds it as `preflight-ref2va.py`, the name the launcher runs. |
| `build_release.sh` | 2026-12-04 | Builds the 4-step release from `20261124-ref2va-av-0ecc04708fcc` plus this repo's `adapter_profiles.json` and `tests/test_adapter_profiles.py`, named and hashed like the earlier releases, read-only. |
| `pool_edit.py` | 2026-11-28 | `exclude` or `admit` worker origins in the gateway's `pool.json`, keeping every other field. Writes `pool-before-*.json` next to itself. |

Each launcher points `here=` at its own record, so the preflight reports land there.

**For a new deployment:**
1. Make a new record directory.
2. Copy in the launcher, `preflight-ref2va.py`, `pool_edit.py` and the validator.
3. Point `here=` at the new record.

## Launch, per node

1. `pool_edit.py exclude` the node's `http://10.2.201.<n>:18090` and `:18091`.
2. If old workers run there, wait for `/healthz` `queued` 0 and stop them: `scancel` their job, or SIGTERM to
   `serve_node.py` if Slurm lost it (below).
3. Submit an 8-GPU allocation from the gateway host:

   ```bash
   sbatch --parsable --partition=all --nodes=1 --ntasks=1 --cpus-per-task=160 --mem=1600G \
     --gres=gpu:nvidia_h200:8 --constraint=h200 --time=0 --requeue \
     --chdir=/home/jeff/sol-h3-h200/releases/20261124-ref2va-av-0ecc04708fcc/Sol-H3 \
     --output=<record>/node-<n>-p18090-%j.log --job-name=h3-ref2va-bsa-<n>-p18090 \
     --nodelist=dc02-gpu-<n>.internal.bigbeargpu.cloud <record>/launch-ref2va-solbsa.sh 18090 4 1
   ```

   - sbatch exports the caller's environment, so submit from a plain login shell or with `env -i`. On 2026-12-03
     the session exported only login variables (checked by name on the workers).
   - Keep the job name `h3-ref2va-*` (the dense jobs were `h3-ref2va-<n>-p18090`): the watchdog restarts only
     `h3-api-*` allocations, and `serve_node.py` itself restarts crashed workers.
4. Wait until both workers' `/healthz` report `ready` and the expected `attention`. On 2026-12-03 all 12 were ready
   4–5 minutes after submission, weight loading and warmup included.
5. Run `validate_solbsa_workers.py <record>/validation.json <video job id> <origins>`, where `<video job id>` is any
   gateway job with an MP4 to use as the video reference.
6. `pool_edit.py admit` the origins. Then check that the gateway `/healthz` shows the workers.
7. Record the jobs in `deployment/jobs.json`. The 2026-12-03 record's `jobs_update.py` is an example.

On 2026-12-03 the six nodes took about 6 minutes from submission to the end of validation.

## Dense or `sol_bsa`

For Ref2VA, `sol_bsa` routes attention with Sol and runs it with the cuDNN BSA kernel:
- Text and audio rows stay exact (sink mode `text_audio`). Reference and target visual rows are routed sparsely.
- It is sparse from the first step and layer: each rank makes 400 sparse calls and 0 dense calls per eight-forward
  request.
- Ulysses moves QKV as INT8 and outputs as FP8; dense uses BF16.
- serve.py refuses direct `sol` for Ref2VA.

**The 2026-12-03 eval-200 A/B** ([report](../evals/ref2va-solbsa-vs-dense-20261203/README.md)) sent the same 200 exact
requests at seed 42 to both backends:
- **Speed.** `sol_bsa` took 0.63× the dense time (median 102 s vs 162 s per request, about the same factor with and
  without a reference video).
- **Quality.** Two Gemini judges scored it equal: pooled 50.5% [45.1, 56.0].
- **Different videos.** Same-seed outputs differ (median PSNR 19 dB). Treat a backend switch as a renderer change:
  don't mix backends within one RL run or eval.

**Back to dense, per node:** exclude, wait for `queued` 0, `scancel` the `sol_bsa` job, resubmit with
`launch-ref2va.sh 18090 4 1`, validate with `validate_ref2va_workers.py`, admit. About 10 minutes for all six nodes.

## SMD Ref2VA 4-step (since 2026-12-04)

At the user's request the 12 workers run the 4-step SMD student (`zjwfufu/SMD-MiniMax-H3-Ref2VA-4step` at `79cee597`)
with `sol_bsa`: Slurm 143–148, record `ref2va-smd4-solbsa-20261204/`.
- **Release.** The base release plus `adapter_profiles.json` with `smd-ref2va-4step`, and its test (`build_release.sh`).
  The workers' `/healthz` `release.source_sha256` hashes only the Python sources, so it is the same as before;
  `adapter.profile` and `release.code_dir` tell the two apart.
- **Staging.** `stage_smd4_lora.py` ran as an `srun --jobid <job> --overlap` step inside each running worker job,
  because ssh to the nodes is refused.
- **Switch.** Exclude all 12, wait for `queued` 0, `scancel` 137–142, `sbatch` with
  `launch-ref2va-smd4-solbsa.sh 18090 4 1` (job names `h3-ref2va-smd4-<n>-p18090`), wait for ready (4.3 minutes),
  run `validate_smd4_workers.py`, admit.
- **[Eval-200 A/B](../evals/ref2va-smd4-vs-smd8-solbsa-20261204/README.md)** against the 8-step `sol_bsa` renders of the
  same exact requests:
  - Speed: 0.58× the 8-step time, or 0.37× dense.
  - Quality: judged worse, 39.1% [33.5, 44.9].
  - It is a different renderer: median PSNR 17 dB against the 8-step render.
  - After it the user chose to keep 4-step.

**Back to 8-step, per node:**
1. Exclude the node and wait for `queued` 0.
2. `scancel` the 4-step job.
3. Resubmit with `launch-ref2va-solbsa.sh 18090 4 1` from the 12-03 record.
4. Validate with `validate_solbsa_workers.py`, then admit.

The 8-step LoRA stays on every node.

## Slurm NODE_FAIL leaves workers running

On 2026-12-01 and 12-02, between 06:10 and 06:52 UTC, Slurm marked every Ref2VA job NODE_FAIL:
- `--requeue` restarted each job, but its preflight refused to start because the old workers still held the GPUs.
- sacct showed the jobs FAILED and sinfo showed the nodes idle, while the gateway still had 12 ready workers. Slurm
  could have placed another job on them.

Before trusting `squeue`/`sinfo`, check the node itself:
- `ps -u jeff` for `serve_node.py`;
- `nvidia-smi`.

To stop workers that run outside Slurm:
1. Exclude them in the pool first.
2. Send SIGTERM to the supervisor, `/var/tmp/jeff-sol-h3/sol-h3-venv/bin/python serve_node.py`. It stops its
   torchrun children within 15 s.
3. Resubmit through sbatch.
