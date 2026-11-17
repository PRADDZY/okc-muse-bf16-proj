# S038 small-token Hopper pooler

Exact parent: S034-grouped-fa3-reuse, patch `8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684`.

Only the pooler caller's architecture predicate changes: SM90 joins SM103. The existing helper restricts Hopper to M<=8. Unpooler, kernels, weights, workspace reservation and launch flags are unchanged. The full parent patch is retained.

The one-H200 harness reconstructs all eight full-K output shards for correctness, checks changing eager/captured inputs, and times a sequence of 62 distinct weights. It compares full projections with one output shard and excludes collectives/norm from timing. It never claims native-gather validation or a service speedup.

Optional torchrun --nproc-per-node=8 executes actual multicast gathers and the pre-expert normalization, including shared-plane interleaving and changing replay inputs. That mode remains unexecuted until a real eight-H200 run.

The 2-BF16-ULP parent comparison is an empirical screening envelope from PR45015. Exceedances are recorded as NUMERICAL_REVIEW_REQUIRED with promotion disabled; the harness does not relax its threshold. FP64 and following-norm diagnostics are reported. A completed diagnostic process can have status PASS while numerical_status requires review. Structural/native-gather failures fail the process. All timing rows remain promotion_eligible=false.

CPU: python -B -m unittest serving.test_pooler_hopper -v

One GPU (controller supplies setup and exact parent reference): python bench_pooler_hopper.py --family pooler_hopper --stock-root /tmp/okc/reference --seed 1301 --output /tmp/okc/session-1.json

The root controller runs fresh seeds1301/1302, 30 alternating pairs of at least20ms, and parent A/A controls. No GPU or official action is performed by the builder.
