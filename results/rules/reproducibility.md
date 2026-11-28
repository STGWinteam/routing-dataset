# No-Qwen conventional control — CDEK synthetic renderer

Scope: only `src/rule_baseline.py` and `results/rules/`. No Qwen/MLX, no training, no
cloud/paid jobs, no edits to `src/generate.py`, `src/evaluate.py`, data, or the build
queue. Each file mutation was gated by the verificator subagent first.

## Input contract (no leakage)

For each row the solver uses ONLY `instruction` (text) and `image` (pixels). The
`image` field is used strictly as a path to open pixels; its basename is never
parsed (no district/variant filename leakage). `target`, `scenario`, `variant`,
`split`, `pair_id` and `id` are never read by the solver. Gold is touched only by
`src/evaluate.py` when scoring the written predictions. No gold IDs are hardcoded.

## Method

1. Deadline (text): regex
   `заказа\s+([A-Za-z]\d+)\s+изменён\s*—\s*новое\s+значение\s+(\d+)\s+минут`
   over `instruction` -> `deadline_updates`. The base/road instruction has no
   `Обновление:` sentence, so nothing is emitted there.
2. Crop a legend-free map body (`y < H-110`, i.e. above the red legend text).
3. Red closure: count pixels with r>150, g<100, b<100; below 100 -> no closure.
4. Nodes: connected components of the exact node-fill colour (225,235,250),
   area 300..900; centroids clustered by row (gap 60) and column (gap 120).
5. Edges: probe the exact road colour (150,158,170) along each candidate
   horizontal/vertical/diagonal segment (skipping the midpoint label box) and
   enumerate detected edges in the renderer's fixed row-major cell order
   (right, down, down-right). This yields the e-ID without scenario metadata.
6. Localize the closure: for each reconstructed edge count red pixels within
   9 px of the segment (t in 0.02..0.98); the argmax edge is emitted as
   `closed_edges`.
7. Cross-check only: fixed-font Pillow template OCR (26 uppercase letters,
   font size 16, 32x32 correlation over +/-4 px shifts) reads the two endpoint
   node labels next to the red mark. It never supplies the e-ID.

The renderer does not draw e-IDs on the map, so literal OCR of an edge ID is
impossible here; the ID comes from deterministic grid+enumeration reconstruction.

## Actual metric (this run)

Primary metric = `joint_exact` (edges multiset AND deadlines exact), from
`src/evaluate.py score`:

| split | rows | valid | edges_multiset | deadlines_exact | joint_exact | triplet_all_correct |
|-------|------|-------|----------------|-----------------|-------------|---------------------|
| train | 24   | 24/24 | 24/24          | 24/24           | 24/24       | 8/8                 |
| val   | 6    | 6/6   | 6/6            | 6/6             | 6/6         | 2/2                 |
| test  | 6    | 6/6   | 6/6            | 6/6             | 6/6         | 2/2                 |

All `joint_strict` and `edges_ordered` are also 36/36 overall. By variant on
held-out test: base 2/2, road 2/2, deadline 2/2. For comparison, the pre-existing
Qwen baseline artifact `results/baseline/score.json` recorded 0/6 test
`joint_exact` (not re-run here).

Reduced detection-only cross-check (supporting, not the primary metric):
endpoint-label OCR matched the gold closed-edge endpoints on 12/12 road rows
(min correlation 0.878, mean 0.914); best-vs-runner-up red score ratio on road
rows ranged ~36x to ~1967x; red pixel counts 1408..2493. Full IDs are credible
here because the reconstruction itself was verified 10/10 on train+val edge
lists before test evaluation, so no reduced-metric substitution was needed.

## Reproduction

```
cd "."
for s in train val test; do
  python3 src/rule_baseline.py --gold data/demo/dataset.jsonl --root data/demo \
    --out results/rules/predictions_${s}.jsonl \
    --details-out results/rules/diagnostics_${s}.jsonl --split ${s}
  python3 src/evaluate.py score --gold data/demo/dataset.jsonl \
    --pred results/rules/predictions_${s}.jsonl --split ${s} \
    --out results/rules/score_${s}.json \
    --details-out results/rules/score_details_${s}.jsonl \
    > results/rules/score_stdout_${s}.json
done
```
Environment: system `python3` (3.9), Pillow 11.3.0, numpy 2.0.2; font
`/System/Library/Fonts/Supplemental/Arial Unicode.ttf`. Deterministic; no
network access used.

Artifacts: `predictions_{train,val,test}.jsonl`, `diagnostics_*.jsonl`,
`score_*.json`, `score_details_*.jsonl`, `score_stdout_*.json`.

## Brittle renderer-specific limits (NOT general vision)

This is a control tuned to one synthetic renderer, not a vision model claim:

- Depends on exact fixed colours (node fill, road grey, red closure), exact
  Pillow rendering without external compression/anti-alias changes, fixed image
  size 1200x860 and fixed legend position (crop at H-110).
- Depends on the fixed row-major node grid (A.. in row-major order), 16-25
  nodes, 4-5 rows/cols and the exact edge enumeration rule from
  `src/generate.py` (right, down, diagonal; diagonals detected by grey pixels).
- Depends on the exact Russian deadline template with the em dash and the
  phrase `новое значение N минут`; paraphrases or a different language break it.
- Assumes exactly one change type per image (base/road/deadline) and a single
  closure mark; multiple marks, overlapping labels, or a deadline rendered into
  the image would break it.
- e-IDs are never printed on the map, so the ID is inferred from renderer
  structure, not read from the image. A renderer that shuffles edge IDs, draws
  different node letters, or uses real OSM geometry invalidates the mapping.
- OCR is limited to 26 uppercase single letters from one fixed font/size; it is
  a cross-check only and would not read arbitrary text.
- Scaling, rotation, noise, JPEG artifacts or a different palette would break
  pixel equality checks. Do NOT generalize the 100% score beyond this renderer.
