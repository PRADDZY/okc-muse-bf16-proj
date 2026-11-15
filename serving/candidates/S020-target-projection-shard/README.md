# S020: target pooler/unpooler output sharding

Status: opt-in source candidate only; no GPU measurement or official submission.
It is not qualified for deployment. The comparison parent is scored S007,
1.0477x, patch SHA256
`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.

The pooler and unpooler use replicated weights and replicated inputs after the
appropriate target TP reduction. S020 gives each TP rank a disjoint contiguous
set of output channels, keeps the full K reduction for each channel, and gathers
the result into the original full row order. It retains full allocated weights
and the existing loader: there is no claimed weight-memory saving.

The generic TP all-gather handles large prefill, including the existing
rank-major-to-row-major conversion. Sequence-parallel and single-rank callers
keep their existing path. Default behavior is unchanged because both controls
below default to false:

- `SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD=1`: enable the experimental generic
  output-sharded path after existing supported paths.
- `SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST=1`: additionally allow the
  existing multicast gather on Hopper when all its workspace, layout, TP-count,
  and <=512-token checks pass. The model reserves its bounded workspace during
  construction, before capture. Larger prefill uses generic all-gather. The
  existing global support guard remains unchanged unless `allow_hopper=True`
  is explicitly passed by this path.

Keeping full K does not prove bitwise identity: changing GEMM output width can
change the selected algorithm and accumulation order. Exact BF16 equality is a
predeclared gate. No numeric tolerance is substituted after a failure.

## Validation and stop conditions

`bench_projection_shard.py` accepts the experiment runner's standard arguments.
Dependencies are `bench_moe.py`, `bench_workspace.py`, and `paired_timing.py`.
Two fresh seeds (1301/1302) use 30 alternating timing blocks of at least 20 ms
per arm. The benchmark enables the experimental flag only within its process.

With one H200, it computes every output shard serially, reconstructs the full
projection, and compares projection and following normalization exactly. It
then measures one shard's compute against a full projection. All such cases are
marked ineligible for promotion. Communication is excluded, so these measurements
cannot validate collective performance, full-stage acceleration, or a serving
score. A fast shard alone is insufficient.
These graphs repeat one layer's weights, so a small shard may remain in L2 while
the full weight does not. This is another reason their compute ratio cannot be
treated as a serving gain; a multi-layer cache trace is required for promotion.

With real `torchrun` ranks, the same harness measures pooler+all-gather+pre-norm
and TP all-reduce+unpooler+the actual FFN normalization/residual boundary. It uses
the source `_reduce_and_unpool` methods from S007 and S020. Every rank must match
exactly after changing inputs. Each timing sample reports the slowest rank.
The optional `--multicast` test requires four or eight real ranks and a valid
CustomAllReduceV2 multicast workspace. No multi-GPU run is authorized or implied
by creating this source artifact.

Synthetic sizes include 1/8/17/128/129/256/512/513/1024/4096/16384 tokens for both
4096-by-8192 pooler and 8192-by-4096 unpooler weights. The one-GPU screen emulates
eight output slices. A two-GPU result still does not validate TP8 performance.
Even TP8 component results require full-model exact-token, peak-memory, and
TTFT checks before deployment; no standalone case is marked promotion eligible.
Generic gather temporaries and CUDA graph pools can increase memory, so the
2 GB allowance must be measured in the complete serving process.

CPU tests validate disabled defaults, rank ownership/full K, gather dimension,
eligibility fallbacks, SP and TP1 integration fallbacks, bounded multicast, and
constructor-time reservation. These are control-flow tests, not CUDA correctness
evidence. No H200 or collective result has been produced as of this source
milestone. Daytona allocation was blocked by its active-sandbox limit; no
unrelated sandbox was changed and no OKC quota was used.
