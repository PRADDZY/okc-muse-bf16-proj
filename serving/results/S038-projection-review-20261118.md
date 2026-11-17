# S038 Hopper small-pooler screen

S038 (`f7e2ddb735927ab842e1d6605b2bde7290abcdba25fefe0ed454d7a4fa14f492`)
completed two fresh H200 processes. Each screened 62 distinct weight sets at
M=1,4,8 with 30 paired blocks and same-parent controls. The local timing is for
one output shard of the eight-shard full-K projection, without gather or norm.
It cannot be projected onto end-to-end service.

| M | S034 full projection | One local shard | Screened compute change |
|---:|---:|---:|---:|
| 1 | ~1282.7 us | ~444.5 us | +188.6% |
| 4 | ~1349.9 us | ~491.1 us | +174.9% |
| 8 | ~1360.7 us | ~497.5 us | +173.5% |

This local ratio compares the full projection with one shard, so the speed is
consistent with distributing that work over eight ranks. The test did not run
the ranks concurrently or measure the all-gather/normalization path.

**Numerical gate failed.** Both processes are `NUMERICAL_REVIEW_REQUIRED`,
with empirical maxima28,116 and28,073 BF16 ULPs against the predeclared2-ULP
screen. Every timing row has `promotion_eligible=false`; native H200 gather is
`NOT_RUN`. These numbers do not establish an acceptable kernel or serving gain.
S038 was not submitted to OKC. The large component timing is retained as a
diagnostic lead only; do not present it as a leaderboard improvement.

The CLI leaderboard response says `hidden=true` and has zero visible rows.
The latest own scored result in local official evidence remains S007 at1.0477x.
The pending S037 L16 check has not been queried in this note.
