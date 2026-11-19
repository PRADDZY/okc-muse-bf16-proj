# S043 Muse prefill graph memory check

One 32-user unscored check on the exact S041 patch with `--cuda-graph-backend-prefill=disabled`. The published S041 check passed correctness, later turns and peak memory at 18,133.5 tok/s/GPU. Its per-user end-to-end speed was 12.9 tok/s and its first/later p90 TTFT was 130.479/2.422 seconds. S037's recorded full-ladder score was 1.4286×.

The S037 TP8 receipt recorded 16.613 GiB per rank for prefill CUDA graphs and 1,822,906 full-cache token slots. The site's workload description and the receipt's mean initial prompt length give about 2.37 million initial tokens across 32 users. Concurrent live occupancy and retractions were unmeasured. The captured pool also loaned memory to the CUDA allocator, so its recorded size overstates the net reclaim. The pinned post-capture KV sizing predicate uses prefill capture availability to decide when to size the cache. The disabled backend takes the earlier eager sizing path.

Check the effective prefill/decode backends, full and SWA capacity, stock-normalized throughput, per-user speed, first/later TTFT, and correctness and peak-memory gates. A passing 32-user check cannot establish a full-ladder score. S042 is a separate experiment.
