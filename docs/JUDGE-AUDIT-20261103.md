# Judge scoring audit - 2026-11-03

## Evidence and scope

No scoring/check job or GPU run was launched. The signed-in Instabox CLI fetched
existing job `1adad13d7d3447a9` using read-only `okc status`. The committed extract
retains benchmark records, summary, and evaluator identity; transport references
and unrelated job metadata are excluded.

Inputs: `TASK.md`, `reference.py`, `checks.py`,
`profiles/judge_official_best_1adad13d7d3447a9.json`, and the archived official
`62edef63ddeb4919` result. Public contract:
https://openkernelchallenge.dev/problems/muse_bf16_proj and
https://openkernelchallenge.dev/rules.

The installed CLI is a stripped, statically linked Go ELF client. Inspecting it
does not establish server-side evaluator behavior. This audit reconstructs the
returned numerical results; it does not claim possession of private harness source.

## Reconstructed estimator

For each shape, with returned raw baseline samples B_i, candidate samples C_i,
and measured replay overhead h:

1. r_i = (B_i - h) / (C_i - h).
2. g_j = sqrt(r_(2j) * r_(2j+1)). The public contract describes these as
   opposite-order pairs; archived arrays verify the adjacent-pair arithmetic.
3. Shape speedup R = median(g_j).
4. Effective baseline time b = median(B_i) - h; effective candidate time c = b/R.
5. Load speedup = sum(weight*b) / sum(weight*c), over its five layers.
6. Overall speedup S = geometric mean of the six load speedups.
7. Displayed score_us = fixed nominal baseline_us / S. Here baseline_us = 4830.8.

The returned calibration obeys h = 2*one_ns - two_ns. The result also contains
gate/parent timing fields, but their execution arrangement is not established
by this identity. Reusing an old h or timing an arbitrary empty graph does not
reproduce the judge's calibration.

`python tools/audit_judge_estimator.py profiles/judge_official_best_1adad13d7d3447a9.json profiles/submission.route_portfolio.official_check_20261101.62edef63ddeb4919.json --output research/judge-audit-20261103.json`

| Official job | Reconstructed speedup | Maximum per-shape relative error from rounded raw samples |
|---|---:|---:|
| 1adad13d7d3447a9 | 1.5845748341488002 | 6.98e-8 |
| 62edef63ddeb4919 | 1.5428375278090232 | 6.13e-8 |

Both overall scores and displayed times reproduce to floating-point precision
using reported effective times. Both reported intervals are exactly +/-1.5% in
these artifacts. That supports the documented minimum interval width, and does
not recover the general confidence-interval algorithm.

## Correctness and lifecycle

- `prepare(weights)` is untimed with a 300-second allowance. `kernel_fn` is
  captured and replayed as a CUDA graph. Fresh activations must be computed each call.
- The public contract specifies cold L2 by reading a buffer larger than L2,
  alternating baseline/candidate work, and checking every timed output.
- Nine extended cases precede timing. There are 30 scored cases, grouped into
  six loads. All five layer weights are 62 in each load, so that common factor
  cancels within a load ratio; the five layer latencies still add.
- BF16 output global relative L2 tolerance is 1%; router tolerance is 0.01%.
  Per-row bound is five times that tolerance with a near-zero norm floor.
  Single-entry probe rows have a stricter 0.1% bound. Weight precision remains
  a contract requirement; tolerances are not permission to lower it.
- Published bandwidth/math floors are comparison estimates, not a score clamp
  or proof that a losslessly compressed implementation cannot beat them.

Normalized-LF SHA-256 of local baseline, reference, and checks exactly matches
the evaluator's recorded file identities. The apparent raw hash differences
come entirely from Windows CRLF line endings.

## Proven differences from Daytona

| Component | Judge evidence | Current Daytona implementation |
|---|---|---|
| Shape estimator | Median of adjacent geometric pair ratios | Full scorer uses median of individual ratios |
| Overhead | Same-run measured subtraction | Raw primary; historical overhead is a sensitivity projection |
| Arm order | Opposite-order baseline/candidate pairs | Permutations across baseline, incumbent, candidate, A/A |
| Timing context | Judge's own replay/calibration arrangement | Python CUDA event wrapper; correctness work between arms |
| Baseline runtime | Pinned judge SGLang environment | Latest runs used explicitly labeled F.linear fallback |
| Noise threshold | Reported CI at least +/-1.5% | Local A/A equivalence gate +/-0.5% |

The maximum difference between median individual ratios and the reconstructed
pair estimator is 0.909% per shape on the best job, and 1.430% on the older job.
These are estimator discrepancies, not kernel speedups. They matter for near
ties; they do not explain multi-fold kernel regressions. Subtracting the same
positive overhead from both arms preserves a fixed shape's latency ordering,
although it changes percentage differences and aggregate weighting.

Do not apply adjacent pairing to old randomized multi-arm samples and label it
judge-equivalent: the required opposite-order collection was not established.
Do not reinterpret old rejected candidates as winners on that basis.

## Score leverage from the actual official best

Holding every other shape fixed, a 10% reduction in pooler M=1 latency produces
only +0.6475% aggregate score; pooler M=8 produces +0.6415%. Pooler M=256 gives
+0.5050%. These are exact score-arithmetic scenarios, not expected speedups.
Many small single-cell wins are therefore insufficient for a large board jump.

## Next implementation gate

Before another tuning campaign, add a separate conformance collection mode:
explicit baseline/candidate order-swapped pairs; preserve both raw samples and
same-session calibration measurements; use the verified original baseline in a
compatible SGLang image; reproduce the paired estimator above. Retain local A/A
controls as a development diagnostic and distinguish them from judge rules.

Unresolved: exact calibration gate implementation, flush geometry and size,
warmup/replay counts across evaluator versions, scheduling/power state, and
private freshness/check sequences. The existing artifact's evaluator code hash
and file hashes allow version comparisons, but do not reveal this code.

The first implementation of this gate is `tools/daytona_judge_pairs.py`,
launched through `tools/daytona_run_full_once.py --judge-shaped-pairs`. It
collects 60 raw samples per arm and shape in 30 adjacent order-swapped pairs,
checks each captured output, and applies the reconstructed estimator. A first
H200 attempt confirmed the official baseline image and both arms' correctness,
but exposed an invalid local sleep-graph calibration: its 9.1–9.3 us estimate
exceeded some M=1 samples. The run stopped at unpooler M=1 after preserving four
shapes of raw samples. The collector now uses the archived official per-shape
overhead for the estimator and records the same-session value only as a proxy.
The corrected full run `profiles/daytona_full_20261103T135611Z.json` passed 39/39
correctness checks per arm, collected 30 shapes with 60 samples per arm, and
passed all 3,600 captured replay checks. Its off-board reconstruction is
1.587203x (3043.592 us), +0.1659% against the archived official best. However,
the sleep-graph proxy remained 9.52–12.24 us, versus archived official overheads
of 3.6–4.7 us. Historical overhead is not proven to match the present session.
The candidate and baseline source hashes match the archived official sources
after LF normalization; the local raw candidate hash differs because its file
uses CRLF. The Daytona public SGLang image digest differs from the private judge
image. This run validates collection and estimator plumbing but does not
establish a leaderboard gain. Details and invocation:
`docs/DAYTONA-JUDGE-PAIRS.md`.

The off-board +0.1659% is entirely a measurement difference: the candidate and
baseline sources match the archived sources after LF normalization. The main
favorable load movement was verify16/M128 (+4.0936% relative speedup); decode16
and decode32 also rose slightly, while decode1, verify1, and verify32 fell.
The source-port `_fixed_cost()` measured 4.10 us, but that was not used by the
reconstruction; archived per-shape overheads were used. The difference is
inside the archived official confidence interval and does not establish a real
kernel gain or an official leaderboard change.

The ST2 candidate remains unmeasured. Judge audit has priority over its next
Daytona run until the collector's runtime and calibration behavior are assessed;
no official quota is authorized by this audit.
