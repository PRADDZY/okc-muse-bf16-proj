# S052 final serving submission

OKC accepted job `8ae9680a63f14261` at 13:20:55 IST on November 20, 2026. Its first status was queued. The previous full-ladder result was S041 at 1.4578×. S052 keeps S041's MoE and verifier code and takes only S042's prefill unpooler. Across separate official 16-user checks, S042's stock-point ratio was 1.470× and its parent S037's was 1.434×. The official combined full-ladder score was 1.5018×, up 3.02% from S041.

## Eight-row target verification

Pareton's public round-nine reports showed shorter post-first-token intervals across all 32 requests, and its public list of changed files included separate full and sliding-window verifier kernels. Its kernel implementations are private. On one Daytona H200, we tested open FlashAttention-3 alternatives using the exact S041 attention backend hash. We timed alternating graph replays with synthetic Muse FP8 page caches, 16 query heads, 2 KV heads, a query width of 8, and the model's attention scale. Inputs and page mappings changed during correctness checks. Each shape had seven paired timing blocks per process.

- At four requests and 8,192 context tokens, four forced full-attention KV splits took about 1.63× as long as automatic splitting in the first seed. At 16 and 32 requests some settings were close to automatic, with no advantage across the measured range. Fixed split counts also changed numerical output in most cases.
- Restricting the sliding-window page table to the union of the eight queries' visible pages gave byte-identical outputs. At the full sliding-layer count of 46, speedup ranged from 0.968× to 0.986× across 14 shape/seed pairs. We omitted this change from S052.
- Forcing the native implementation to disable grouped-query head packing lost time at every measured shape in both processes, for both full and sliding-window attention. This screen covered the seven batch/context pairs recorded in the raw JSON. It cannot reproduce Pareton's private kernels, model acceptance, service throughput or eight-rank communication.

[Baseline timings](https://api.pareton.ai/v1/rounds/96de7756-2666-436a-965c-2ab5571363f5/entries/1431/report) · [Candidate timings](https://api.pareton.ai/v1/rounds/96de7756-2666-436a-965c-2ab5571363f5/entries/1439/report) · [H200 raw results](../../D051-verify-splitkv)

## Final patch verification

All 15 installed files matched the frozen combined manifest in the official pinned image. The installed S052 unpooler produced identical BF16 values to the full projection after concatenating the eight rank-local outputs, for three prefill sizes in each of two seeds. The single-GPU fixture supplied already-reduced inputs and emulated rank slicing and assembly. Actual NVLink reductions, gathers and full-model service time require OKC.

| Prefill rows | Full GEMM, µs | One rank's GEMM, µs |
|---:|---:|---:|
| 4,096 | 399–415 | 55–57 |
| 8,192 | 834–884 | 106–113 |
| 16,384 | 1,664–1,671 | 210–212 |

The locally measured delta is a component result. OKC measured an official gain of 0.0440× over S041. All four frontier ratios increased, with the largest increase at four concurrent users (1.4515× to 1.5407×). See the [verified result](verified-result.json). The remote patch passed its pinned-base apply check and matched `0cb261b4b124ae6b079de4ce8e19a426efff0ad8afe4fad7b8ac62f2e8f3ecfa` before submission. Daytona deleted the sandbox after results were retrieved.

[Projection timings](../../S052-unpool-H200.json) · [Submission receipt](submission.json)
