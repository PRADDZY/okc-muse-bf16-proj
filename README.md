# Open Kernel Challenge: Muse BF16 Projections

Private research archive for the Open Kernel Challenge problem muse_bf16_proj.
The submitted artifact remains one Python file; the other files here preserve
candidate history, challenge specifications, official job outputs, and the
research needed to reproduce and later publish the work.

## Verified snapshot (2026-10-30)

- Best official job: eeffc67036b44877
- Score: 1.577445x; 3062.42 microseconds; confidence interval 1.55378–1.60111x
- Correctness: 9/9 tests passed
- Leaderboard snapshot: rank 25; the user later reported rank 27 on 2026-10-30
- Fifth-place cutoff in the archived snapshot: about 1.607x
- Target: verified top five, then at least 1.70x and the best measured score
- Official scores use OKC H200 runs; the Daytona preflight and full comparison
  are development-only and do not establish a leaderboard score

Check the official leaderboard, screening state, and daily allowance before
using any of these dated values.

## Research record

Read docs/LOCKED-PLAN.md for the staged optimization plan and current research.
Each logical candidate change and its associated official result will be
committed and pushed. A candidate is promoted only after correctness and
measured aggregate improvement.

## Archive map

- submission.py: current best scored source
- submission.*.py: preserved candidate snapshots
- profiles/: official JSON summaries, per-shape profiles, Daytona development
  benchmarks, and logs
- archive/instabox/: remote-only historical source variants
- TASK.md and AGENTS.md: challenge contract and workflow
- docs/LOCKED-PLAN.md: experiment order, quota budget, and paper leads

No OKC token, GitHub credential, or other secret belongs in this repository.
