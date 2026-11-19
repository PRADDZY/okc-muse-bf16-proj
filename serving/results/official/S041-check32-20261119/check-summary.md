# S041 32-user serving check

Job `af0253ab05cc44a5` completed with PASS for the submitted S041 patch
`bf30078b116b11b8953c5937267f4083015c4331932d4ba37a790cbeb5121909`.
Correctness and the later-turn gate passed. GPU memory was 0.0 GiB over stock.

| 32-user metric | S037 scored rung | S041 check | Change |
| --- | ---: | ---: | ---: |
| Ratio vs stock | 1.4109× | 1.436× indicative | +0.0251× |
| Throughput per GPU | 17,912.0 tok/s | 18,133.5 tok/s | +1.24% |
| First-turn TTFT p90 | 131.187 s | 130.479 s | −0.708 s |
| Later-turn TTFT p90 | 2.494 s | 2.422 s | −0.072 s |

The check used one repetition and its own same-node stock comparator.
The comparison with S037 is across runs at the same load.
S037's 1.4286× remains the scored full-ladder benchmark.
S042 was queued at the time of this result fetch.

[S041 terminal receipt](terminal.json) · [S037 full result](../S037-scored-20261118/terminal.json)
