# Final stage — compact scientific summary

## Decision and chronology
- Lead selection recorded BEFORE final access at 2026-11-28T07:27:24Z in `FINAL_DECISION_RECORD.md`: Gen2 RANDOM; no Gen3 (dev ceiling reached, no compelling new intervention).
- Final data first opened at 2026-11-28T07:29:01Z. All three adapters (Gen1, Gen2 targeted, Gen2 random) were then scored identically on the same 30 final rows and separately on 12 Russian OSM rows. No retuning at any point.
- Final synthetic draw is from the consequence-filtered generator pool; OSM is a repeated retest with no OSM examples in any training set.
- Selection ranking may differ on final; it did not — the dev ordering was preserved.

## Methods
- Model: cached `mlx-community/Qwen3-VL-2B-Instruct-4bit`; offline flags on; M4 Pro; MLX peak ~3.285 GB per 30-row inference.
- Identical prompt/decode for all adapters and both datasets: `apply_chat_template(processor, config, instruction, num_images=1)` → `mlx_generate(max_tokens=256, temperature=0.0, verbose=False)`, only `adapter_path` differs.
- Gen2 adapters: matched continuation from the same Gen1 adapter (fresh optimizer), 36 rows/arm, 30 iters, rank 8, batch 1, lr 1e-4, seed 11, max_seq_length 4096, <=12 min/<=20 GB; targeted 289.5 s, random 262.1 s. Train loss is training-quality evidence only, not test performance.
- Invalid/truncated outputs are never repaired or counted correct.

## Final synthetic holdout (30 rows, 10 pair_ids)
| Adapter | valid | joint_exact | base joint | deadline joint | road joint | pair(base,road) | pair(base,deadline) | triplet | runtime s |
|---|---|---|---|---|---|---|---|---|---|
| Gen1 | 30/30 | 25/30 | 10/10 | 10/10 | 5/10 | 5/10 | 10/10 | 5/10 | 140.7 |
| Gen2 targeted | 30/30 | 26/30 | 10/10 | 10/10 | 6/10 | 6/10 | 10/10 | 6/10 | 146.3 |
| Gen2 random (selected) | 30/30 | 28/30 | 10/10 | 10/10 | 8/10 | 8/10 | 10/10 | 8/10 | 138.7 |

Deadline retention on final was perfect for all adapters: 10/10 deadline-positive rows and 20/20 deadline-negative rows. Road closure IDs matched gold on 5, 6 and 8 road rows respectively.

## Russian OSM retest (12 rows, 4 pair_ids)
| Adapter | valid | joint_exact | base joint | deadline joint | road joint | pair(base,road) | pair(base,deadline) | triplet | runtime s |
|---|---|---|---|---|---|---|---|---|---|
| Gen1 | 12/12 | 8/12 | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 0/4 | 55.9 |
| Gen2 targeted | 12/12 | 8/12 | 4/4 | 4/4 | 0/4 | 0/4 | 4/4 | 0/4 | 58.3 |
| Gen2 random | 12/12 | 9/12 | 4/4 | 4/4 | 1/4 | 1/4 | 4/4 | 1/4 | 54.8 |

Deadline retention on OSM was perfect for all adapters (4/4 positive, 8/8 negative).

## Interpretation
- The selected random arm improved final joint_exact by +3/30 and road pair success by +3/10 over Gen1, with no loss of validity or deadline performance.
- Transfer to unseen OSM geometry remains weak: road pair success 0/4 for Gen1 and targeted, 1/4 for random, despite perfect deadline/validity retention. This is a bounded result under a 36-row/arm matched adaptation with no OSM training rows; it is not a claim of general map reading.
- No third training, no Gen3, no source/data edits, no cloud, no queue edits, no nested agents.

## Artifacts
- Machine record: `results/adaptive/final_comparison.json`; full Markdown dump: `results/adaptive/final_comparison.md`; run log: `results/adaptive/final_log.txt`.
- Per-adapter raw/infer_info/score/details/structured: `results/adaptive/{gen1,gen2_targeted,gen2_random}_{final,osm}_*.{jsonl,json}`.
- Decision record: `results/adaptive/FINAL_DECISION_RECORD.md`; dev record: `results/adaptive/dev_comparison.{json,md}`; repo state unchanged outside results/adaptive.
