# Final-stage decision record (written BEFORE opening final data)

- Recorded (UTC): 2026-11-28T07:27:24Z (lead green light received immediately before this record).
- Lead decision: select **Gen2 RANDOM** for the final stage (dev road pairs 6/6 vs Gen2 targeted 4/6 vs Gen1 3/6).
- Gen3: **NOT approved / not started** — selected random hits the dev ceiling (6/6 road pairs) and there is no compelling new intervention at this stage.
- Final stage must still score **all three** adapters (Gen1, Gen2 targeted, Gen2 random) identically on the same 30 final rows and on 12 Russian OSM rows separately; `--selected gen2_random` is metadata only.
- No retuning after final; selection ranking may differ on final and that result will be reported as-is.
- Final synthetic draw is from the consequence-filtered pool (generator manifest); OSM is a repeated retest (no OSM examples in any training set).

## Chronology to date
1. Two dev prep attempts failed before any GPU work (missing `results/adaptive/inputs/` dir; then relative image paths in copied JSONL). Both fixed; no adapters or predictions were produced by the failed attempts.
2. Successful dev run: two bounded sequential trainings from the same Gen1 adapter (targeted and random, N=36 rows each, 30 iters, seed 11, rank 8, batch 1, lr 1e-4, max_seq_length 4096, <=12 min/<=20 GB): targeted 289.5 s, random 262.1 s, each adapter 34,913,190 bytes, MLX peak ~19.648 GB.
3. Common dev evaluation (18 rows, identical T=0 prompt/decode, ~83 s per adapter, 0 failures):
   - Gen1: valid 18/18, joint_exact 15/18, road exact 3/6, road pairs 3/6, deadline pairs 6/6, triplet 3/6; deadline retention 6/6 positive + 12/12 negative.
   - Gen2 targeted: valid 18/18, joint_exact 16/18, road exact 4/6, road pairs 4/6, deadline pairs 6/6, triplet 4/6; deadline retention 6/6 + 12/12.
   - Gen2 random: valid 18/18, joint_exact 18/18, road exact 6/6, road pairs 6/6, deadline pairs 6/6, triplet 6/6; deadline retention 6/6 + 12/12.
4. Per-pair diagnostic: Gen1 missed v-001, v-002, v-006; targeted fixed v-001/v-002 but regressed v-005 and still missed v-006; random fixed all six.
5. Lead selected random before final data was opened. No Gen3.

## Attestation
- `data/adaptive/final/dataset.jsonl` has NOT been opened, scored, or summarized at the time this record is written.
- No source/data edits, no cloud, no queue edits, no nested agents, no third training.
- All writes confined to `results/adaptive/`.
