mlx-vlm VLM SFT export -- STATUS: NOT TESTED (no training was run).
Each row is the upstream-verified schema:
  {"images": ["/abs/path/map.png"], "messages": [{"role":"user",...},{"role":"assistant",...}]}
Verified in upstream README + docs/training.md 'Row formats' AND in the loader
  VisionDataset.process (which reads images/messages directly):
  https://github.com/Neywa-Labs/mlx-vlm/blob/main/docs/training.md#row-formats
  https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/trainer/datasets/next_token.py
Splits: train.jsonl, valid.jsonl, test.jsonl (mlx-vlm also accepts validation.jsonl).
Image paths are ABSOLUTE (no image copying, no silent dropping); a missing
image is a hard error. The hidden `scenario` field is never exported.

Train command example (4-bit base already quantized => QLoRA-style):
  python -m mlx_vlm.train --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data <this-dir> --algorithm sft --train-on-completions --batch-size 1 --gradient-accumulation-steps 4 --iters 100 --max-minutes 30 --max-memory-gb 20 --adapter-file adapters/sft/weights.safetensors
Install: pip install -U 'mlx-vlm[train]' (Python 3.10+).
NOT TESTED here: no training/inference ran, no weights downloaded.
