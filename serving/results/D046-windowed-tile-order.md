# Windowed expert tile ordering

**Decision** Reject this schedule. Both H200 processes reproduced slower
median completion across the full matrix. The official best remains S037 at
**1.4286×**. Neither an official check nor a scored attempt was used.

The experiment compared the installed S037 CUDA kernel with one separately
compiled variant. The variant lets up to eight expert token tiles reach the
second matrix multiply before claiming the next window. It uses the same
route data, weight layout and math. A run used two distinct layers per rank,
eight sequential logical ranks, 24 paired trials, a 128 MiB cache flush
before each arm, and the slowest rank measured separately in each arm.

| Token rows | Routing | Seed 1301 extra time | Seed 1302 extra time |
| ---: | --- | ---: | ---: |
| 8 | Uniform | 14.0% | 15.5% |
| 32 | Uniform | 4.1% | 4.7% |
| 128 | Uniform | 3.3% | 3.3% |
| 256 | Uniform | 3.7% | 3.5% |
| 256 | Skewed | 6.4% | 6.3% |
| 4,096 | Uniform | 6.7% | 6.4% |
| 16,384 | Uniform | 5.8% | 5.6% |
| 16,384 | Skewed | 2.1% | 2.3% |

The percentage is the median paired relative increase in elapsed time.
Only the two skewed 16,384-token confidence intervals include zero. The
256-token baseline-versus-baseline controls center near 0.14% extra time
and both confidence intervals include zero. All 576 recorded comparisons,
including controls, matched the S037 BF16 graph outputs bit-for-bit.

At 16,384 rows, Nsight Compute recorded **1.245 GB to 1.480 GB** of DRAM reads
on the selected rank in seed 1301, up 18.9%. In seed 1302 reads increased from
**1.240 GB to 1.690 GB**, up 36.3%. The schedule increased the measured traffic
it was intended to reduce. The synthetic benchmark measured hardware counters
and paired timing in separate runs. TP8 communication and full service remain
unmeasured. Daytona cleanup reported zero remaining sandboxes.

The next unresolved large cost is the replicated prefill input and output
projections. D042 measured substantial local compute savings from sharding them,
but S042 and S044 require all eight ranks to establish collective latency
and checkpoint-level correctness. The existing local measurements do not
establish a four-load candidate for 2×.

[First process](D046-run1/session-1.json) · [Second process](D046-run1/session-2.json) ·
[Baseline dependency profile](D045-moe-schedule-profile.md) ·
[Projection results](D042-projection-rows-review.md)
