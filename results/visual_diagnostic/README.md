# Bounded visual diagnosis: VAL districts 09-10

- Scope: 6 synthetic val images (09/10 x base/road/deadline); original test 11-12 NOT used.
- Fixed compact prompt (identical for every image/model/mode): `На карте закрытая дорога показана красным пунктиром с красным крестиком и подписью ЗАКРЫТО; красный текст в легенде внизу — не дорога. Есть ли на карте закрытая дорога? Ответь строго одним JSON-объектом без пояснений: {"has_closed": true или false, "edge_id": "eNN" если есть, иначе null}.`
- Crops: fixed box (0, 0, 1200, 750) for EVERY image; legend excluded; no target-dependent geometry or IDs.
- Decode: max_tokens=128, temperature=0.0, offline.
- Base/deadline maps byte-identical: {"district-09": {"base": "ad6a5dc1e7a09305", "deadline": "ad6a5dc1e7a09305", "identical": true}, "district-10": {"base": "3bb763257204be8b", "deadline": "3bb763257204be8b", "identical": true}}

## Results (presence = has_closed correct; FP = closed claimed on base/deadline; ID = exact edge id)
| model/mode | n | parse_ok | presence | FP | FN | exact ID | ID|present | base-FP | road-presence |
|---|---|---|---|---|---|---|---|---|---|
| base/full | 6 | 6 | 2/6 | 4/4 | 0/2 | 0/2 | 0 | 2/2 | 2/2 |
| base/crop | 6 | 6 | 4/6 | 2/4 | 0/2 | 0/2 | 0 | 1/2 | 2/2 |
| adapter/full | 6 | 6 | 2/6 | 4/4 | 0/2 | 0/2 | 0 | 2/2 | 2/2 |
| adapter/crop | 6 | 6 | 6/6 | 0/4 | 0/2 | 0/2 | 0 | 0/2 | 2/2 |

## Pitfalls / caveats (do NOT generalise from this tiny pilot)
- Edge IDs are NOT printed on the map; only node letters A.. and the red ЗАКРЫТО label are visible. Exact ID requires reconstructing the generator's edge enumeration, so low ID accuracy is expected even when visual presence is detected.
- The legend contains red text ('Красный пунктир и крест — закрытая дорога.'), a false-positive confound in full images; the crop removes it and the fixed prompt explicitly says legend red is not a road.
- base and deadline images are byte-identical per district, so negatives are repeated measures, not independent evidence; FP counts are pooled base+deadline.
- Full and crop are the same fixed geometry for all images; no GT-specific crop or IDs were used.
- Temperature 0; parse failures are reported, never counted correct. Tiny n (6 images x 2 modes x 2 models); no broader quality claim is made.

See answers.jsonl for every raw answer and summary.json for full aggregates/config.
