# S041: skip masked remote-route zero stores

Exact S037 plus one opt-in mode in the grouped NVFP4 kernel. The S037
production path returns per-route rows and immediately runs
`fused_post_expert_norm_weighted_sum` with mapped expert IDs. That Triton
finalizer does not load rows whose IDs are negative. S041 therefore lets
`gather_k` visit only local sorted rows in this path. The default wrapper
still zeroes remote rows. The identity-normalization fallback and ordinary
Marlin path retain their previous semantics.

A GPU result is required before an OKC check. Promotion requires two fresh
H200 processes, masked-output and graph-replay correctness, and paired
component gain outside the A/A interval. Only the official serving check
and scored ladder can establish a leaderboard gain.
