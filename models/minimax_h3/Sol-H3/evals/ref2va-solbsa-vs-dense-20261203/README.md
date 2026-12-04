# Ref2VA eval-200: `sol_bsa` vs dense attention (2026-12-03)

**Question.** The H200 Ref2VA workers ran dense attention. Is `sol_bsa` sparse attention faster, and does it render
Ref2VA as well? The user asked for the test, and for the fleet to be moved to `sol_bsa` to run it.

**Answer.**
- `sol_bsa` takes **0.63×** the dense time.
- Two Gemini judges found **no quality difference**: `sol_bsa` won **50.5%** [45.1, 56.0] of 200 requests, pooled.
- For the same request and seed it renders a **visibly different** video (median PSNR 19 dB). Switching backends is
  therefore a renderer change.

## Method

**Requests.** The canonical Ref2VA eval of 200 rows: 100 PAI R2V reference-to-video and 100 video edits. The rows are
in verl's `data/ref2va_mixed_eval_200_cir.jsonl`. The dense baseline is that file's SMD seed-42 render of each row's
Context-IR prompt.
- `scripts/build_requests.py` recovers every call from its gateway job record (`cir.job_id` in the row's provenance)
  and checks it against the row:
  - the prompt equals `h3_context_ir`;
  - seed 42 and the target;
  - every reference's type, role, bytes and SHA-256, in order;
  - the local MP4 is the job's output.
  - All 200 match (`requests/check.json`).
- It also recovers the 200 R1.1 best-of-4 picks (`_cir_r11.jsonl`). Each of those has its own Context-IR rewrite and
  seed (43–46).

**Renderer.**
- **Dense baseline:** the GMI Ref2VA gateway, 4×H100 workers, release `20261124-ref2va-av-0ecc04708fcc`.
- **`sol_bsa`:** the main H200 gateway, all 12 Ref2VA workers on `sol_bsa` since 2026-12-03 23:06 UTC. Same release,
  `smd-ref2va-8step`, 4×H200, weight sharding, gate off ([kit](../../ref2va_workers/README.md)).
- `scripts/render.py` sends the original client's body. Every new job record has the dense record's target, seed and
  conditions, and 400 sparse / 0 dense attention calls on each rank.
- For dense Ref2VA, H200 and H100 render almost the same video: 4 of 9 MP4s were identical, the rest ≥36 dB in the
  worst frame. So the hardware change is small next to the backend change.

**Judges.** `scripts/judge.py`: two Gemini models on Vertex, the RL run's Ref2VA eval judge (judge 1) and a second
model (judge 2).
- Both use rubric R1.1 (reference fidelity first), the user's request and the labelled references, and see both
  videos in both orders.
- Thinking HIGH, seed 0, media resolution HIGH.
- A row scores 1, 0.5 or 0 for `sol_bsa`.
- Every call was served by the model requested.
- The model ids are not in this public copy: pass them in `SOL_H3_JUDGE_MODELS`.

**Similarity.** `scripts/psnr.py` runs ffmpeg's PSNR between the two videos of each row.

## Results (n = 200)

**Win rate for `sol_bsa`** (95% bootstrap CI over rows; p from a sign-flip test against 0.5):

| Judge | All | Editing (100) | PAI R2V (100) | Order-consistent rows | First shown picked |
|---|---|---|---|---|---|
| Judge 1 | 50.75% [45.0, 56.5], p 0.87 | 51.0% | 50.5% | 71.5% | 59.8% |
| Judge 2 | 50.25% [44.25, 56.25], p 1.0 | 53.5% | 47.0% | 77.5% | 51.2% |
| Pooled | 50.5% [45.1, 56.0], p 0.90 | 52.3% | 48.8% | — | — |

- The judges agree on 69% of rows.
- A judged loss of more than about 5 points is excluded.

**Speed.** `pipeline_s` per request; dense on 4×H100, `sol_bsa` on 4×H200 (H200 ≈ H100 for dense Ref2VA).

| Requests | Dense median | `sol_bsa` median | Ratio (geomean) |
|---|---|---|---|
| All 200 | 162.0 s | 102.1 s | 0.633 |
| Video edits, 10 s (100) | 162.4 s | 103.7 s | 0.64 |
| No video reference (92; images, some with an audio clip) | 84.4 s | 45.8 s | 0.62 |

- The saving grows with output length. Without a video reference it is 0.82× at 4–5 s (18 requests) and 0.56× at
  15 s (51).
- GPU-slot time shows the same ratio (0.637).
- The 12-worker pool rendered all 200 in 24.4 minutes (first gateway start to last finish), with no failure or retry.

**PSNR, `sol_bsa` vs dense, same seed:**
- Average PSNR: median 19.2 dB (p10 15.7, p90 26.2). Editing 20.8 dB (the source video pins the layout), PAI 17.6 dB.
- Worst-frame median: 14.8 dB.
- The win rate does not depend on it: 51.5% in the lower-PSNR half, 49.5% in the higher.

## Reading

- `sol_bsa` is worth its speed for Ref2VA: 1.58× the throughput at no detectable cost in judged quality.
- It is not a near-copy of dense. The eight-step sampler carries the sparse error into a different sample, as a
  different seed would, of the same judged quality.
  - Never mix the two backends within one RL run or eval.
  - When a run resumes on the `sol_bsa` pool, re-evaluate its starting checkpoint there.
- The A/B changes two things at once: sparse routing and the INT8/FP8 Ulysses transport (dense uses BF16). The result
  covers the pair.

## Files

- `scripts/`: what ran. To rerun:
  1. Copy the scripts into a study directory; outputs go to its parent.
  2. Forward `127.0.0.1:28193` to the gateway.
  3. Run `build_requests.py`, then `render.py --in-flight 24`, then
     `SOL_H3_JUDGE_MODELS=<a>,<b> judge.py --watch`, then `psnr.py`, then `analyze.py`.

  `judge.py` needs the Ref2VA judge study's `judge_lib.py`/`media.py`, verl's `examples/video_agents/ref2va_inputs.py`
  and the R1.1 rubric. Their paths are in the script.
- `summary.json`: every number above. `rows.json`: one entry per row. It holds request hashes, both job ids and
  video hashes, timings, attention calls, PSNR and every pick. It holds no prompt text and no reference media.
  `analyze.py --labels judge_1,judge_2 --out summary.json --rows rows.json` writes both.
- `requests/check.json`: the request recovery check.
- **Full study** (videos, judge records with reasons, exact requests with prompts): GMI
  `/home/jeff/rl-benchmarks/ref2va-solbsa-vs-dense-20261203/`.
- **Deployment record:** gateway host `/home/jeff/sol-h3-h200/deployment/ref2va-solbsa-20261203/`.
