# Ref2VA eval-200: SMD 4-step vs 8-step, both with `sol_bsa` (2026-12-04)

**Question.** The H200 Ref2VA workers ran the SMD Ref2VA 8-step student with `sol_bsa` attention. Is the 4-step student
(`smd-ref2va-4step`) as good, and how much faster? The user asked for the comparison and for the fleet to run 4-step
for it.

**Answer.**
- 4-step takes **0.58×** the 8-step time with `sol_bsa`, or 0.37× the original dense 8-step time.
- Two Gemini judges prefer the 8-step render: 4-step wins only **39.1%** [33.5, 44.9] of 200 requests (p = 0.0002).
- The loss is larger on PAI reference-to-video (36%) than on video edits (42%).
- The same request and seed give a different video (median PSNR 17 dB against the 8-step render).
- `sol_bsa` itself cost nothing measurable ([12-03 report](../ref2va-solbsa-vs-dense-20261203/README.md)). Halving the
  steps does cost quality.

## Method

- **Requests.** The 200 exact seed-42 requests of the
  [12-03 sol_bsa vs dense study](../ref2va-solbsa-vs-dense-20261203/README.md): 100 video edits and 100 PAI R2V. Their
  recovery check is that study's `requests/check.json`.
  - Every 4-step job record has the 8-step job's task, seed, target and references (bytes and SHA-256, in order),
    and its output frame count.
  - No row failed or was retried.
- **Renderer.** Both arms ran on the same 12 four-GPU H200 workers: same nodes, `sol_bsa`, gate off, weight sharding.
  - **8-step (baseline):** `smd-ref2va-8step`, release `0ecc04708fcc`, rendered 12-03.
  - **4-step:** `smd-ref2va-4step`, release `20261204-ref2va-smd4-8689e2b37868`
    ([kit](../../ref2va_workers/README.md#smd-ref2va-4-step-since-2026-12-04)).
  - Every 4-step job reports 4 forwards and 200 sparse / 0 dense calls on each rank (8-step: 400 / 0).
- **The 4-step adapter.** `zjwfufu/SMD-MiniMax-H3-Ref2VA-4step` at `79cee597`. Its `sampling.json` differs from the
  8-step one only in `student_sample_steps` (final step ×0.5, shifts 12/3, `transformer_ref`, base `939557dc`), and its
  inference code and LoRA config are byte-identical to the 8-step release's.
- **Judges.** The same two Gemini models and settings as the 12-03 study:
  - rubric R1.1, both orders, thinking HIGH, seed 0, media resolution HIGH;
  - AB = 4-step shown first;
  - all 800 calls served by the model requested.
  - The model ids are not in this copy: pass them in `SOL_H3_JUDGE_MODELS`.

## Results (n = 200)

**Win rate for the 4-step render** (95% bootstrap CI over rows; p from a sign-flip test against 0.5):

| Judge | All | Editing (100) | PAI R2V (100) | Order-consistent rows | First shown picked |
|---|---|---|---|---|---|
| Judge 1 | 39.25% [33.25, 45.5], p 0.0009 | 39.5% | 39.0% | 81.5% | 54.7% |
| Judge 2 | 39.0% [32.75, 45.25], p 0.001 | 45.0% | 33.0% | 90.0% | 50.0% |
| Pooled | **39.1% [33.5, 44.9], p 0.0002** | 42.25%, p 0.08 | 36.0%, p 0.001 | — | — |

- The judges agree on 71.5% of rows.
- Both judges are more order-consistent than in the 12-03 judging (71.5% and 77.5%). They see a real difference here.

**Speed.** `pipeline_s`; both arms on the same workers.

| Requests | 8-step median | 4-step median | Ratio (geomean) |
|---|---|---|---|
| All 200 | 102.1 s | 60.4 s | 0.583 |
| 4–5 s, images, with or without an audio clip (18) | 12.4 s | 7.7 s | 0.61 |
| 15 s, images (51) | 48.4 s | 26.8 s | 0.55 |
| 10 s video edits (100) | 103.7 s | 61.4 s | 0.59 |

- GPU-slot time shows the same ratio (0.591).
- Against the dense renders of the same requests: 0.369×.
- The 12 workers rendered all 200 in 13.1 minutes, against 24.4 for 8-step.

**PSNR, 4-step vs 8-step, same seed:**
- Average: median 17.3 dB (editing 18.6, PAI 16.3). `sol_bsa` vs dense was 19.2 dB.
- Worst-frame median: 13.8 dB.

## Reading

- The 4-step student trades about 11 points of judged preference for 1.7× the throughput.
  - It is not a drop-in replacement for the 8-step renderer in evals or RL rewards.
  - It may fit throughput-bound uses that tolerate the loss.
- The loss is weaker on video edits. There the source video pins most of the frame. This is a guess, not tested.
- Treat 4-step and 8-step as different renderers: never mix them within one run or eval.
- After this A/B the user chose to keep the H200 Ref2VA workers on 4-step (2026-12-04).

## Files

- `scripts/`: what ran, adapted from the 12-03 study. `common.py` names the 8-step baseline study.
  To rerun: `render.py`, then `SOL_H3_JUDGE_MODELS=<a>,<b> judge.py --watch`, then `psnr.py`, then `analyze.py`.
- `summary.json`: every number above. `analyze.py --labels judge_1,judge_2 --out summary.json --rows rows.json`
  writes it and `rows.json`.
- `rows.json`: one entry per row. It holds request hashes, both job ids and video hashes, timings, attention calls,
  PSNR and every pick. It holds no prompt text and no reference media.
- **Full study** (videos, judge records with reasons): GMI `/home/jeff/rl-benchmarks/ref2va-smd4-vs-smd8-solbsa-20261204/`.
- **Deployment record:** gateway host `/home/jeff/sol-h3-h200/deployment/ref2va-smd4-solbsa-20261204/`.
