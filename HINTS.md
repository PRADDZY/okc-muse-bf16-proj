# Active AKO4ALL campaign

- Protect the official best `submission.keell0renz_standalone.py` SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523` (job `1adad13d7d3447a9`) until an official result proves a better artifact. The older `submission.py` is a historical artifact containing compressed code and must not be submitted.
- Use the existing Daytona H200 full evaluator and report each run's score and gain/regression.
- Never run `okc check` or `okc submit` without asking the user first.
- Require correctness, actual route evidence, and repeated paired timing before promoting a kernel.
- Start with boring foundations and contract details before complex kernel rewrites; use bounded reproducible measurements instead of skipping basic checks. Source: user prompt, 2026-11-01.
- From the user's prompt and approved plan: use Daytona H200 first; an OKC check requires explicit permission after two independent full-correctness sessions show at least 2% aggregate gain against the official best. Request separate permission for a submission. Initial budget is eight GPU-hours; use a single agent.
- Submit readable source only; preserve attribution and licenses. Archived official overhead is a sensitivity estimate, not a portable measurement of Daytona overhead. Do not withdraw historical runs; the user chose to handle those.
- From the user's prompt: after every experiment run, report its measured delta against the current official leaderboard best, clearly labeling local-only estimates and unchanged official score.
