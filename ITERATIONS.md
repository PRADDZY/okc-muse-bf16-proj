# AKO4ALL Iterations

Protected incumbent: `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.

| Iteration | Mechanism | Artifact SHA-256 | H200 evidence | Correctness | Decision |
|---|---|---|---|---|---|
| Baseline setup | Active incumbent; establish A/A and focused NCU evidence | incumbent hash above | Pending | Pending | Pending |

## Baseline diagnostic attempt 1 — H200 NCU probe (2026-10-31)

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** correctness-gated `ncu --section SpeedOfLight` probes of qkv-gate M=1, O M=1, pooler M=1, unpooler M=1, unpooler M=8, and router M=16.
- **Prediction:** identify the measured resources behind small-load latency before writing a kernel change.
- **Budget/kill:** one Daytona H200 session; stop profiling if the sandbox TTL is approached.
- **Result:** all six profiled paths passed local correctness and NCU completed. The process printed the incumbent dispatch table and inherited cuBLASLt tuner selections. The wrapper returned `scores={}` because NCU diagnostic mode does not run aggregate timing; this is not an A/A or score result. Artifact: `profiles/daytona_full_20261031T210910Z.json` (and associated NCU report/log).
- **Decision:** `KEEP VARIANT` as diagnostic evidence; extract the report and run paired A/A separately before treating latency differences as actionable.
