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
