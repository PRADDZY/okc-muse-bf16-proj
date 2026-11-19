# Hopper sequence-parallel prefill

The experiment starts from the exact S041 patch and changes ownership of
large pure-prefill token rows during the decoder stack. The staged runtime
uses the existing prefill sequence-parallel flag with a Hopper TP8/EP8
Marlin branch. It keeps residuals, the pooler, pre-expert norm, and unpooler
row-local and reconstructs the full token order at attention, logits,
and DFlash capture boundaries.

## Rejected prototypes

- S045 stopped before timing. The fused router's unpacked call returns two
  outputs, and the prototype expected three. [First H200 run](S045-run1.json)
- S045b fixed the router ABI and guarded mixed and padded graph replay. On
  one H200 at 4,096 rows, its pooled and normalized activation matched S041
  exactly. Sharding the router changed the two cuBLAS multiplication shapes.
  The resulting route scores differed by up to 1.94e-7, and two
  route IDs differed. That changed downstream expert outputs by up to 0.701
  and failed the equivalence gate before timing. [Second H200 run](S045b-run1.json)

## Full-shape router repair

S045c gathers the original BF16 feed-forward rows and uses the full-shape
S041 router on a side stream. It also retains the stricter FullCG graph
guard. The router input gather adds about 224 MiB per layer per rank under
the 16,384-row ring model. The small separate routing-table gathers are
removed. The H200 replay stands in for collectives and applies the actual
row-local kernels. It measures the original and sharded projection and
normalization work, including an S044 compute comparison that leaves the
original routing and normalization full-size.

Both fresh H200 processes passed 216 exact sampled comparisons, covering
the original route IDs, route scores,
expert outputs, and unpooler outputs on sampled 4,096- and 16,384-row
inputs. They also matched captured outputs and rank-ordered local collective
emulation. Timings exclude communication and the unchanged grouped experts.
The S044 column measures its local compute pattern with the pooler gather
supplied separately.

| Rows | S041 per layer | S044 compute per layer | S045c per layer | Median paired saving vs S041 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 895–900 µs | 208 µs | 190 µs | 703–711 µs |
| 16,384 | 3,612–3,614 µs | 743 µs | 670–671 µs | 2,942–2,946 µs |

The comparison with the S044 compute model saves 16.9–17.7 µs at 4,096 rows
and 71.5–72.0 µs at 16,384. The grouped expert kernel, attention, and TP8
collective time are outside these measurements. The attention output and MoE
reductions need full-node validation because the serving implementation now
uses reduce-scatter at those boundaries. S045c and S044 each add about
224 MiB per rank per layer over S041 under the ideal ring-volume model.
S045c gathers the router input where S044 gathers the unpooler output.
Daytona reported zero remaining sandboxes. [Passing H200 receipt](S045c-run1.json)

OKC accepted the exact S045c patch with `--enable-layernorm-sp` for one
unscored check at 32 users, job `cc0d01a0762445fa`. The validated patch is
`184885eaa0557374cda2cc8c429902d6bf13880a36fada877947763462a4fb9e`.
The check result is pending. No scored attempt was used. The recorded
official best remains S037 at 1.4286×, a zero change from the start of this
experiment. [Official check receipt](official/S045c-check32-20261120/request.json)
