# Daytona judge-estimator collector

`tools/daytona_judge_pairs.py` collects a development-only baseline/candidate
comparison on an H200 and applies the estimator reconstructed from archived OKC
results. Launch it through the existing Daytona wrapper:

```powershell
python tools/daytona_run_full_once.py `
  --judge-shaped-pairs `
  --candidate submission.keell0renz_standalone.py `
  --baseline-contract baseline.py
```

The collector checks both arms on the nine extended cases and all 30 scored
cases before timing. For each scored shape it records 60 raw samples per arm.
Adjacent samples use opposite baseline/candidate order, producing 30
order-swapped pairs. It flushes the existing 1 GiB buffer outside each event
interval, uses fresh inputs, and checks each captured graph output after replay.
The JSON retains raw timing arrays, archived overhead values, same-session
calibration-proxy samples, pair ratios, effective times, source hashes, and
per-load/overall reconstructed score arithmetic.

The score calculation follows the observed official result format: subtract a
per-shape overhead value from an archived official run from each raw sample;
take the median geometric mean of adjacent ratios; use the median baseline time
minus overhead as the effective baseline; sum weighted effective times by load;
take the geometric mean of six load speedups; divide the audited 4830.8 us
nominal baseline by that speedup. The same-session `torch.cuda._sleep(1)` replay
measurement is recorded as a diagnostic and does not replace the archived
value. The first H200 attempt showed why: that proxy was 9.1–9.3 us, while the
archived judge overheads range from 3.6–4.7 us and some M=1 replay samples were
below the proxy.

The corrected full run is `profiles/daytona_full_20261103T135611Z.json` and
`.log`. Baseline and candidate passed 39/39 correctness cases each, all 30
shapes were collected, and all 3,600 timed outputs passed replay checks. Using
the historical overhead, the off-board estimator returned 1.587203x
(3043.592 us), +0.1659% versus the archived official best; load speedups were
1.7090x, 1.6027x, 1.5225x, 2.0570x, 1.4963x, and 1.2456x. The second-run
sleep-graph proxy was 9.52-12.24 us and does not reproduce judge calibration.
The +0.1659% score difference is inside the archived official run's reported
CI [1.560806, 1.608343]. The local candidate's raw SHA is `a6259337…` because
its file uses CRLF; after LF normalization it matches the archived submitted
candidate SHA exactly: `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`.
The baseline likewise matches its official LF-normalized SHA. The public
Daytona SGLang image differs from the private judge image. The Daytona image was
`lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a`;
the archived judge image was
`localhost:30500/kc/judge@sha256:8c102d00529abd8b80898116ac64a9c8f66bbd256d56142be4b96fb626e89452`.
Treat the near-parity estimate as a measurement-path diagnostic, not evidence
of an official leaderboard improvement.

### What accounts for the +0.1659% arithmetic

The candidate source is identical to the archived official source after LF
normalization, and the baseline source matches too. There was no kernel change.
The aggregate difference comes from this run's per-load timings versus the
archived official run:

| Load | Archived official | Daytona reconstruction | Relative shift |
|---|---:|---:|---:|
| decode1 | 1.722510x | 1.709042x | -0.7819% |
| decode16 | 1.593878x | 1.602693x | +0.5530% |
| decode32 | 1.509359x | 1.522459x | +0.8679% |
| verify1 | 2.094291x | 2.057003x | -1.7805% |
| verify16 | 1.437475x | 1.496320x | +4.0936% |
| verify32 | 1.268907x | 1.245626x | -1.8348% |

The biggest favorable movement was verify16/M128; verify1 and verify32 moved
the other way and erased most of it. These are measurement/session shifts, not
an implementation improvement. The off-board +0.1659% is inside the archived
official confidence interval and has not changed the official leaderboard.

The candidate's source-port `_fixed_cost()` logged one-node 4.74 us,
two-node 5.38 us, and overhead 4.10 us in this run. That value was not used in
the score calculation, which instead reused archived per-shape overheads. The
separate sleep-graph proxy is not a valid substitute for judge calibration.

This is **not judge-equivalent timing**. It uses historical per-shape overhead,
which may differ from the current session; the private calibration gate
arrangement is unknown. The exact evaluator runtime, cold-cache sequence,
warmup counts, input freshness procedure, and confidence-interval algorithm
also remain unresolved. The output therefore leaves `official_score`,
`leaderboard_delta`, and official confidence interval unset, and labels its
score as off-board. Use the public SGLang image above, which imports the official
`baseline.py`; an alternate image with the F.linear fallback is not a valid run
of this collector. The private judge image digest remains different.

The mode consumes no OKC quota. It is separate from the existing randomized
multi-arm/A-A development runner; A/A remains a local noise diagnostic and is
not presented as an official judge rule.
