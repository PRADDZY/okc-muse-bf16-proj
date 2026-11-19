# D042 · S037 projection compute on H200

Two fresh processes on one H200 completed 11 shapes each. Both used the exact
scored S037 patch `e3c19dcf…2860` and its default Hopper BF16 dispatcher.
Each comparison used 62 distinct synthetic layer weights, 30 paired graph timing
blocks of at least 20 ms per arm, and 30 parent A/A blocks. Exact comparison used
one synthetic weight per shape and three changed inputs per process, with
serial reconstruction of all eight row slices. It checked eager and graph
outputs, expert pre-norm for the pooler, and both the FFN boundary output and
FP32 residual stream for the unpooler.

| Projection | Input rows | Parent compute per layer | One shard per layer | Paired saving per layer | Additional collective time budget per layer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooler | 4,093 | 415.11–416.78 µs | 55.48–55.55 µs | 360.03–361.11 µs | 354.78–357.59 µs |
| Unpooler | 4,093 | 421.68–422.12 µs | 55.71–55.78 µs | 366.07–366.33 µs | 360.38–361.15 µs |
| Pooler | 16,384 | 1,688.67–1,690.16 µs | 207.30–210.01 µs | 1,480.40–1,481.26 µs | 1,469.47–1,474.57 µs |
| Unpooler | 16,384 | 1,705.95–1,708.14 µs | 214.75–215.86 µs | 1,493.24–1,493.77 µs | 1,477.48–1,478.75 µs |

The budget is the lower paired 95% bootstrap endpoint minus the largest absolute
parent A/A endpoint, divided by 62. All four rows passed the sampled exact-output
checks. Pooler M128 and M256 differed in both seeds and remain excluded.
The 4,093-row diagnostic reconstructs padded slices and trims three rows. Its raw
traffic field uses an equal-padded ring comparison, which undercounts the
unpooler's incremental planned traffic by 43,008 bytes against an unpadded
parent. S042 sends equal, unpadded slices only. The full 16,384-row traffic
calculation is unaffected.

## S042 prototype

[S042](../candidates/S042-prefill-unpool-reduce-scatter/manifest.json)
replaces all-reduce at the start of the unpooler with reduce-scatter, local
full-width BF16 projection, and all-gather. It selects large, evenly divisible
prefill batches on SM90 with TP8/EP8. The branch falls back for deterministic
collectives, sequence/context/data parallel paths, small or uneven token
counts, and unsupported inputs. The threshold of 512 rows per rank brackets
the first large measured shape. It is an experimental starting point.

At 16,384 rows the new sequence adds 112 MiB per rank per layer under ideal ring
receive accounting. S042 advances as a prototype because the measured local
compute margin is repeatable. Native collective latency, BF16 reduction order,
peak serving memory, full-model correctness and score all require TP8.
The protected full score remains **1.4286×**. This experiment used zero
official checks or scored runs. Daytona cleanup confirmed zero remaining sandboxes.

- [Controller evidence](D042-run1.json)
- [Seed 1301](D042-run1/session-1.json)
- [Seed 1302](D042-run1/session-2.json)
