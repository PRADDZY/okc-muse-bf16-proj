# OKC serving campaign and preflight

Preparation targets SGLang v0.5.23 at the exact commit and image in `settings.json`.
This directory contains isolated candidate source patches and off-board validation tools.
Current implementation, experiment decisions and next gates are in [CAMPAIGN.md](CAMPAIGN.md).
Best own full-ladder serving score: S037 **1.4286x** (job `77189fe684d04206`),
up from S007 **1.0477x**. The score is recorded in
[`protected-best.json`](results/official/protected-best.json) and the
[S037 receipt](results/official/S037-scored-20261118/score-summary.md). The
[November 16 report](results/optimization-round-20261116.md) is historical.
The dated preflight snapshot below remains historical evidence. Official checks and submissions require Pratik's
approval; no script here can consume OKC quota.

## Candidate workflow

```powershell
.venv-serving/Scripts/python.exe -m unittest serving.test_candidates -v
.venv-serving/Scripts/python.exe -m serving.run_experiment CANDIDATE --output serving/results/UNIQUE-RUN.json
.venv-serving/Scripts/python.exe -m serving.report_experiment serving/results/UNIQUE-RUN.json
```

Use a fresh result path and a candidate chosen from the campaign decisions. Experiments
allocate and delete one H200; DFlash requires two and is blocked by actual admission,
despite the usage API's reported quota of two. Experiments
verify the pinned image source hashes, run two separate Python processes and preserve
the raw paired measurements. Use sequential allocations after the concurrent admission
failures documented in the campaign. The test scope is a synthetic component, not the
816B model or the hidden judge. New candidates' official scores and leaderboard deltas remain unmeasured.

`candidates/*/patch.diff` are readable, independent patches against the official base.
Each manifest binds the patch and changed source files to SHA-256 identities. The
manifest's initial status describes artifact creation; `decision.json` records the
current measured verdict, with its evidence path. The
`build_candidates` tool regenerates S002-S005 from the pinned upstream checkout; S001
is exported with `export_candidate`. Do not regenerate an artifact after attaching
measurements without verifying that its hash is unchanged.

`prepare_official` refreshes the live contract and account quota, stages a tested survivor
on Instabox, and checks its remote hash, pinned clean base and patch application.
It then prints the exact check command for individual approval.
It never invokes that command. See the campaign for load selection and deadline buffers.

Observe an already accepted official request independently of GPU work:

```powershell
.venv-serving/Scripts/python.exe -m serving.watch_official serving/results/official/S007-check16-20261114
```

The observer polls every 60 seconds until a documented terminal response, waiting
for the result payload if success is published first. It never submits or cancels.
Transport failures retain the last valid response and back off to five minutes.
Only one observer may write an evidence directory. After an interruption, restart
this command for the same receipt; a completed terminal record is preserved.

Future staging can select `--users 1|4|16|32` and `--attempt unique-id`.
Preparations are separate files under the candidate's `preparations/` directory,
and separate remote folders; the original submitted receipt is never overwritten.
Each prepared command still requires its own user approval.

## Current state (2026-11-12)

- The serving track is open, as verified at 18:07 UTC. The pinned contract is unchanged;
  the account has all one scored run and three checks remaining for the UTC day.
- Windows Daytona CLI: 0.231.1, release checksum verified. The separate `.venv-serving`
  environment pins SDK 0.231.1 and the Hugging Face client; old experiment environments are preserved.
- Instabox OKC: 0.8.0. Official `okc serve init` completed at `/data/workspace/okc-serving`.
  Its clean `sglang` checkout is pinned; `patch.diff` is empty and flags have no overrides.
- Daytona Personal and Hugging Face logins succeeded. Target-model access initially
  returned 403; after the user submitted the access request, both model access checks passed.
- Personal has two on-demand GPU slots. Capacity responses expose `availableSandboxes`:
  dozens of H200 units were reported, but no eight-H200 allocation was available.
  Do not infer whole-node capacity from the total unit count.
- Pratik declined requesting a quota increase. Full-model Daytona testing therefore
  remains blocked. Use one H200 for component readiness and component measurements;
  these cannot validate TP8 collectives, full-model correctness, memory, or serving score.
- The persistent `okc-serving-v0523` volume was created. A marker survived deletion of
  the writer and was read by a second CPU sandbox. Both sandboxes were deleted and
  reconciliation found zero remaining sandboxes for the test. Earlier failures are retained.
- This organization rejects the `queue_timeout` create option. Bound SDK calls and reconcile
  run-labelled allocations instead; do not set that unsupported option.
- Both notification modes encountered stalled CPU attempts. The SDK timeout alone did
  not reliably bound the Windows controller. `supervisor.py` now runs each allocation
  workflow in a separate process, enforces phase and total deadlines, and reconciles
  only that run's labels after terminating a stalled worker. A deliberate blocking-worker
  test verifies termination. All 22 local tests pass.
- Model staging is incomplete: the final CPU retry was stopped before reporting a
  ready sandbox, and API reconciliation found zero remaining sandboxes. Do not repeat
  the full 543 GB prefetch while full-model hardware is unavailable.
- The one-H200 component readiness check **passed at 18:12 UTC** in 345 seconds including
  allocation/build/cleanup. The pinned image reported SGLang 0.5.23, Torch 2.14.1+cu130,
  Triton 3.8.0 and FlashInfer 0.7.2; native CUDA compilation and execution passed. One
  H200 was allocated and deleted; reconciliation confirmed zero remaining sandboxes.
  Evidence: `results/component-smoke-20261112.json`. No official quota was used;
  no serving speedup has been measured.

Latest static evidence is in `results/preflight-20261112-latest.json`; storage evidence
is in `results/storage-smoke-20261112-final.json`. Earlier snapshots are preserved.
`settings.json` selects the model-cache result used by static preflight. These snapshots
must be refreshed before use.

## Static checks (Windows controller)

From the repository root:

```powershell
uv venv .venv-serving --python 3.13
uv pip install --python .venv-serving/Scripts/python.exe -r serving/requirements.txt
.venv-serving/Scripts/python.exe -m unittest serving.test_preflight -v
.venv-serving/Scripts/python.exe -m serving.preflight --stage static
# Once a candidate exists, include both patch and permitted flag overrides:
.venv-serving/Scripts/python.exe -m serving.preflight --stage static --patch serving/patch.diff --flags serving/flags
```

The checker is read-only apart from its local JSON report. PASS means the named check
passed, not that the entire submission is ready. Required FAIL/BLOCKED/UNTESTED checks
prevent an overall PASS. An empty patch is a stock-preparation artifact, not a candidate.
Flag checks enforce policy; SGLang must also accept every flag at runtime.

`python -m serving.freeze` captures the public API contract, full documentation, and
model file manifests. It refuses critical contract drift unless explicitly refreshed,
and never silently changes the pinned base/image. The official initialized RULES.md is
also retained. Semantic losslessness and maintainability require review in addition to
the structural validator.

## Access and resources

Authenticate with `daytona login` and `.venv-serving/Scripts/hf.exe auth login`.
The scripts use cached credentials in memory and never include them in reports.
Hugging Face model approval is distinct from login. Verify access to the target before
downloading large files or allocating eight GPUs.

If full-model access becomes available, use one on-demand eight-H200 sandbox, with
128 vCPU, 1536 GiB RAM, and 2048 GiB disk.
Stock requests 160 decimal GB of HiCache per rank: roughly 1.28 TB across TP8. Require
quota >=8, an available eight-GPU slot, adequate existing GPU credits, and working
NVLink/NVSwitch. No automatic top-ups, substitute GPUs, or multi-host fallback.
Use a four-hour lifetime cap; bound pending allocation to 30 minutes client-side and
reconcile only its unique run labels on timeout. Keep a persistent volume mounted at
`/mnt/okc`. CPU defaults and a regular snapshot suffice for storage preparation.

`python -m serving.storage_smoke` performs a CPU-only persistence test. It creates and
deletes two short-lived default sandboxes and preserves the volume. It may consume CPU
credits. It is not part of the read-only preflight.

For the currently permitted single-H200 component readiness check:

```powershell
.venv-serving/Scripts/python.exe -m serving.component_smoke --output serving/results/component-smoke.json
```

This script allocates **one H200** in the pinned image, requests 16 vCPU/96 GiB RAM/
128 GiB disk, enforces a 30-minute lifetime cap, and deletes its allocation. It checks
device identity, runtime imports, exact SGLang version, and compilation/execution of
readable CUDA source. It requires no model weights. GPU capacity/quota checks run first;
there is no alternate-GPU fallback. Multi-GPU and stock-model checks remain UNTESTED.
This is a paid readiness check, not a performance benchmark.

## Model staging (CPU sandbox, after access is approved)

Deferred while the eight-GPU quota is unavailable. The controller command is
`python -m serving.prefetch_models --output serving/results/model-prefetch.json`.
It applies independent process deadlines in addition to sandbox TTL and SDK timeouts.

Upload `model_cache.py` and `snapshots/models.json` to the CPU preparation sandbox;
provide the Hugging Face credential privately, not in command lines or reports.
Install only the pinned Hugging Face tooling in that preparation environment, then run:

```sh
python model_cache.py --manifest models.json --root /mnt/okc/models
```

The tool checks access before large downloads, pins revisions, verifies sizes and available
SHA256 hashes, and writes completion markers only after verification. The two repositories
total about 543 GB, excluding image/build caches. Stage the files onto local GPU-node disk
at `/opt/okc-models` and run `--verify-only` there. Do not benchmark model loading through
the FUSE volume or store credentials on it. Confirm completion markers before allocating GPUs.

Daytona's FUSE volume rejected Hugging Face `snapshot_download(local_dir=...)` file locks.
The cache tool therefore streams files directly without filesystem locks, verifies the
download hash, and rereads stored files for final integrity checks. Interrupted files
have no completion marker; retries verify and reuse complete files.

## GPU and stock checks (not yet run)

From the controller, for an existing sandbox:

```powershell
.venv-serving/Scripts/python.exe -m serving.preflight --stage gpu --sandbox-id SANDBOX_ID
```

This uploads a diagnostic script, checks eight H200s, peer access, NVLink, host memory,
disk, runtime imports, NCCL collectives, and compilation/execution of readable CUDA source.
Model startup and stock repeatability remain UNTESTED until separately executed.

Use the official pinned image. Transfer the clean pinned SGLang checkout from Instabox,
including `python` and `benchmark/agentic-rollout`, to the GPU node. Run
`pip install -e /sgl-workspace/sglang/python --no-deps --no-build-isolation`; preserve the
pinned image's dependencies. Upload this directory's runner and manifests. On the node:

```sh
python stock_run.py --contract contract.json --model-manifest models.json --suite smoke --output /mnt/okc/results/smoke
python stock_run.py --contract contract.json --model-manifest models.json --suite baseline --output /mnt/okc/results/stock-A1
python stock_run.py --contract contract.json --model-manifest models.json --suite baseline --output /mnt/okc/results/stock-A2
```

Each invocation owns a fresh server process, enforces a bounded runtime, saves failure
evidence, and terminates its server process group. It uses official launch settings,
mapping model identifiers only to locally verified snapshots. The upstream full-history
client requests greedy generation, ignores EOS to return the requested token count,
and checks returned counts. Warmup is separate. Baseline cases cover 1/4/16/32 users,
16K/80K initial contexts, four turns, and 128/512-token outputs. Identical seeds and
fresh server processes make A/A repeatability measurable.

The workload is synthetic and is not the hidden judge. Preserve raw latency/throughput
curves, failures, source/image identity and per-run logs. Do not turn a component gain or
fixed-concurrency ratio into an official score. Numerical drift, actual peak memory,
TTFT limits, profiler evidence and stock A/A analysis remain required before claiming
candidate readiness. Profiler runs must be separate from timing runs.

Before any official run, refresh preflight and show Pratik the exact patch/flags, local
evidence, known gaps, runtime and remaining quota. Ask for approval for that specific run.
Preparing these tools does not authorize a check or submission.
