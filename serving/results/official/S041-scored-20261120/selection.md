# S041 scored submission

OKC accepted scored job `95fe9f8d20534988` on 2026-11-20 IST. The submitted
patch and the flags file match the 32-user check `af0253ab05cc44a5` byte for
byte. No launch overrides are active. The protected full-ladder result at
submission time was S037 at **1.4286×**. [Submission receipt](request.json)

| Candidate or family | Evidence available at submission | Decision |
| --- | --- | --- |
| S041 masked remote stores | 32-user check passed token correctness, later-turn TTFT and peak memory. It measured 18,133.5 tok/s/GPU vs S037's 17,912.0 at that load across separate runs. | Score the checked patch. |
| S042 unpooler sharding | L16 check was queued. One-device projection tests excluded native collectives. | Keep the queued check. |
| S043 disabled prefill graph | L32 check was queued. The full-model allocation and timing effects are unknown. | Keep the queued check. |
| S044 sharded pooler and unpooler | Measured local projection savings. The full node adds roughly 224 MiB per rank per large layer iteration in the traffic model. | Await native TP8 evidence. |
| S045c sequence-parallel prefill | L32 check was queued. The two H200 component runs passed sampled comparisons with emulated collectives. | Keep the queued check. |
| 16-row speculative verifier | Fewer target calls in proxy trace replay. The H200 FP8 full-attention gate failed across 1/4/16/32 requests. The eager timing also exceeded the low-load headroom. | Reject this verifier for scoring. |
| Earlier attention, MoE, and cache variants | Historical checks either trailed current performance, failed a service gate, or had component-only or negative results. | Retain the validated S041 path. |

The log-log frontier screen estimates **1.4344×** with S041's observed 32-user
rung and S037's measurements at 1, 4, and 16 users. This is an estimated gain
of **0.0058×** over the protected full score. Both 32-user measurements used
one repetition. A 0.5% regression in throughput and per-user speed at the
three unmeasured loads lowers the estimate to 1.4284×.
[S041 check](../S041-check32-20261119/check-summary.md) ·
[S037 score](../S037-scored-20261118/score-summary.md)
