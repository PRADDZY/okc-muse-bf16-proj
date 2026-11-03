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

This is **not judge-equivalent timing**. It uses historical per-shape overhead,
which may differ from the current session; the private calibration gate
arrangement is unknown. The exact evaluator runtime, cold-cache sequence,
warmup counts, input freshness procedure, and confidence-interval algorithm
also remain unresolved. The output therefore leaves `official_score`,
`leaderboard_delta`, and official confidence interval unset, and labels its
score as off-board. Use the official baseline image; an alternate image with the
F.linear fallback is not a valid run of this collector.

The mode consumes no OKC quota. It is separate from the existing randomized
multi-arm/A-A development runner; A/A remains a local noise diagnostic and is
not presented as an official judge rule.
