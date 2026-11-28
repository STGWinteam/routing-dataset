# Gen2 matched-arm dev comparison

- Generated (UTC): 2026-11-28T07:24:29Z
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit; offline flags HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1
- Prompt/decode: reused verbatim from results/labelled_benchmark/run_v2.py `infer` (T=0, max_tokens=256); only adapter_path differs.
- Caps: iters=30 (max 36), rank 8, alpha 16, batch 1, lr 1e-4, seed=11, max_seq_length=4096, <=20 GB, <=12 min/arm.

## stage
"dev"

## errors
[]

## input_validation
{
  "paths": {
    "train": "./data/adaptive/train_gen2/dataset.jsonl",
    "dev": "./data/adaptive/dev/dataset.jsonl",
    "manifest_dir": "./data/adaptive/train_gen2"
  },
  "present": {
    "train": true,
    "dev": true
  },
  "manifest_path": "./data/adaptive/train_gen2/manifest.json",
  "manifest_top_keys": [
    "alternative_mark_diagnostic",
    "arms",
    "candidate_pool",
    "generator",
    "label_edge_ids",
    "methodology",
    "no_model_claims",
    "note",
    "per_group",
    "profile",
    "reuse",
    "seed",
    "seed2",
    "split",
    "summary",
    "two_axis_diagnostics"
  ],
  "per_group_key": "per_group",
  "group_count": 24,
  "raw_arm_labels": {
    "targeted": 12,
    "random": 12
  },
  "train_rows": 72,
  "unresolved_count": 0,
  "unresolved_ids_sample": [],
  "rows_by_arm": {
    "targeted": 36,
    "random": 36
  }
}

## arm_data
{
  "targeted": {
    "rows_available": 36,
    "rows_used": 36,
    "train_ids": [
      "adaptive-gen2-t-001-base",
      "adaptive-gen2-t-001-deadline",
      "adaptive-gen2-t-001-road",
      "adaptive-gen2-t-002-base",
      "adaptive-gen2-t-002-deadline",
      "adaptive-gen2-t-002-road",
      "adaptive-gen2-t-003-base",
      "adaptive-gen2-t-003-deadline",
      "adaptive-gen2-t-003-road",
      "adaptive-gen2-t-004-base",
      "adaptive-gen2-t-004-deadline",
      "adaptive-gen2-t-004-road",
      "adaptive-gen2-t-005-base",
      "adaptive-gen2-t-005-deadline",
      "adaptive-gen2-t-005-road",
      "adaptive-gen2-t-006-base",
      "adaptive-gen2-t-006-deadline",
      "adaptive-gen2-t-006-road",
      "adaptive-gen2-t-007-base",
      "adaptive-gen2-t-007-deadline",
      "adaptive-gen2-t-007-road",
      "adaptive-gen2-t-008-base",
      "adaptive-gen2-t-008-deadline",
      "adaptive-gen2-t-008-road",
      "adaptive-gen2-t-009-base",
      "adaptive-gen2-t-009-deadline",
      "adaptive-gen2-t-009-road",
      "adaptive-gen2-t-010-base",
      "adaptive-gen2-t-010-deadline",
      "adaptive-gen2-t-010-road",
      "adaptive-gen2-t-011-base",
      "adaptive-gen2-t-011-deadline",
      "adaptive-gen2-t-011-road",
      "adaptive-gen2-t-012-base",
      "adaptive-gen2-t-012-deadline",
      "adaptive-gen2-t-012-road"
    ],
    "sft_dir": "./results/adaptive/sft/targeted",
    "export_wall": 0.032,
    "image_root": "./data/adaptive/train_gen2"
  },
  "random": {
    "rows_available": 36,
    "rows_used": 36,
    "train_ids": [
      "adaptive-gen2-t-013-base",
      "adaptive-gen2-t-013-deadline",
      "adaptive-gen2-t-013-road",
      "adaptive-gen2-t-014-base",
      "adaptive-gen2-t-014-deadline",
      "adaptive-gen2-t-014-road",
      "adaptive-gen2-t-015-base",
      "adaptive-gen2-t-015-deadline",
      "adaptive-gen2-t-015-road",
      "adaptive-gen2-t-016-base",
      "adaptive-gen2-t-016-deadline",
      "adaptive-gen2-t-016-road",
      "adaptive-gen2-t-017-base",
      "adaptive-gen2-t-017-deadline",
      "adaptive-gen2-t-017-road",
      "adaptive-gen2-t-018-base",
      "adaptive-gen2-t-018-deadline",
      "adaptive-gen2-t-018-road",
      "adaptive-gen2-t-019-base",
      "adaptive-gen2-t-019-deadline",
      "adaptive-gen2-t-019-road",
      "adaptive-gen2-t-020-base",
      "adaptive-gen2-t-020-deadline",
      "adaptive-gen2-t-020-road",
      "adaptive-gen2-t-021-base",
      "adaptive-gen2-t-021-deadline",
      "adaptive-gen2-t-021-road",
      "adaptive-gen2-t-022-base",
      "adaptive-gen2-t-022-deadline",
      "adaptive-gen2-t-022-road",
      "adaptive-gen2-t-023-base",
      "adaptive-gen2-t-023-deadline",
      "adaptive-gen2-t-023-road",
      "adaptive-gen2-t-024-base",
      "adaptive-gen2-t-024-deadline",
      "adaptive-gen2-t-024-road"
    ],
    "sft_dir": "./results/adaptive/sft/random",
    "export_wall": 0.031,
    "image_root": "./data/adaptive/train_gen2"
  }
}

## matched_n
36

## training
{
  "targeted": {
    "arm": "targeted",
    "exit": 0,
    "wall": 289.459,
    "adapter_exists": true,
    "adapter_bytes": 34913190,
    "train_points": [
      [
        5,
        0.003253076789957104
      ],
      [
        10,
        0.6636278599868586
      ],
      [
        15,
        0.05631540218989054
      ],
      [
        20,
        0.24307485939799875
      ],
      [
        25,
        0.08590781835862148
      ],
      [
        30,
        0.16824916692880484
      ]
    ],
    "max_active_gb": 3.654,
    "max_peak_gb": 19.647577347,
    "cmd": "python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/adaptive/sft/targeted' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 30 --max-seq-length 4096 --max-iters 36 --max-minutes 12 --max-memory-gb 20 --seed 11 --resume-adapter-file './results/labelled_benchmark/adapters/fresh_sft.safetensors' --progress-file './results/adaptive/progress_gen2_targeted.jsonl' --adapter-file './results/adaptive/adapters/gen2_targeted.safetensors'"
  },
  "random": {
    "arm": "random",
    "exit": 0,
    "wall": 262.085,
    "adapter_exists": true,
    "adapter_bytes": 34913190,
    "train_points": [
      [
        5,
        0.0033969572096159964
      ],
      [
        10,
        0.6558989065664785
      ],
      [
        15,
        0.04961603217654758
      ],
      [
        20,
        0.23827616373697916
      ],
      [
        25,
        0.2447350584430459
      ],
      [
        30,
        0.017523976472707894
      ]
    ],
    "max_active_gb": 3.654,
    "max_peak_gb": 19.647825442,
    "cmd": "python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/adaptive/sft/random' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 30 --max-seq-length 4096 --max-iters 36 --max-minutes 12 --max-memory-gb 20 --seed 11 --resume-adapter-file './results/labelled_benchmark/adapters/fresh_sft.safetensors' --progress-file './results/adaptive/progress_gen2_random.jsonl' --adapter-file './results/adaptive/adapters/gen2_random.safetensors'"
  }
}

## dev_original_splits
{
  "val": 18
}

## dev
{
  "gen1": {
    "infer": {
      "wall": 84.436,
      "info": {
        "adapter": "./results/labelled_benchmark/adapters/fresh_sft.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/dev_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 18,
        "phase": "gen1_dev",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.487,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 83.228
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen1_dev --gold './results/adaptive/inputs/dev_scored.jsonl' --split test --out './results/adaptive/gen1_dev_raw.jsonl' --info './results/adaptive/gen1_dev_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'"
    },
    "score": {
      "wall": 0.034,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/dev_scored.jsonl' --pred './results/adaptive/gen1_dev_raw.jsonl' --out './results/adaptive/gen1_dev_score.json' --details-out './results/adaptive/gen1_dev_details.jsonl'"
    },
    "metrics": {
      "n_rows": 18,
      "status_breakdown": {
        "ok": 18
      },
      "valid": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "joint_exact": {
        "correct": 15,
        "rate": 0.833333,
        "total": 18
      },
      "edges_multiset": {
        "correct": 15,
        "rate": 0.833333,
        "total": 18
      },
      "deadlines_exact": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "by_variant_joint": {
        "base": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "deadline": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "road": {
          "correct": 3,
          "rate": 0.5,
          "total": 6
        }
      },
      "road_exact": 3,
      "road_pair_success": {
        "correct": 3,
        "total": 6
      },
      "deadline_positive_retention": {
        "correct": 6,
        "total": 6
      },
      "deadline_negative_retention": {
        "correct": 12,
        "total": 12
      },
      "closure_exact_on_road": 3
    }
  },
  "gen2_targeted": {
    "infer": {
      "wall": 83.548,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_targeted.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/dev_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 18,
        "phase": "gen2_targeted_dev",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.488,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 82.844
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_targeted_dev --gold './results/adaptive/inputs/dev_scored.jsonl' --split test --out './results/adaptive/gen2_targeted_dev_raw.jsonl' --info './results/adaptive/gen2_targeted_dev_infer_info.json' --adapter './results/adaptive/adapters/gen2_targeted.safetensors'"
    },
    "score": {
      "wall": 0.034,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/dev_scored.jsonl' --pred './results/adaptive/gen2_targeted_dev_raw.jsonl' --out './results/adaptive/gen2_targeted_dev_score.json' --details-out './results/adaptive/gen2_targeted_dev_details.jsonl'"
    },
    "metrics": {
      "n_rows": 18,
      "status_breakdown": {
        "ok": 18
      },
      "valid": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "joint_exact": {
        "correct": 16,
        "rate": 0.888889,
        "total": 18
      },
      "edges_multiset": {
        "correct": 16,
        "rate": 0.888889,
        "total": 18
      },
      "deadlines_exact": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "by_variant_joint": {
        "base": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "deadline": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "road": {
          "correct": 4,
          "rate": 0.666667,
          "total": 6
        }
      },
      "road_exact": 4,
      "road_pair_success": {
        "correct": 4,
        "total": 6
      },
      "deadline_positive_retention": {
        "correct": 6,
        "total": 6
      },
      "deadline_negative_retention": {
        "correct": 12,
        "total": 12
      },
      "closure_exact_on_road": 4
    }
  },
  "gen2_random": {
    "infer": {
      "wall": 84.706,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_random.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/dev_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 18,
        "phase": "gen2_random_dev",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.488,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 83.993
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_random_dev --gold './results/adaptive/inputs/dev_scored.jsonl' --split test --out './results/adaptive/gen2_random_dev_raw.jsonl' --info './results/adaptive/gen2_random_dev_infer_info.json' --adapter './results/adaptive/adapters/gen2_random.safetensors'"
    },
    "score": {
      "wall": 0.035,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/dev_scored.jsonl' --pred './results/adaptive/gen2_random_dev_raw.jsonl' --out './results/adaptive/gen2_random_dev_score.json' --details-out './results/adaptive/gen2_random_dev_details.jsonl'"
    },
    "metrics": {
      "n_rows": 18,
      "status_breakdown": {
        "ok": 18
      },
      "valid": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "joint_exact": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "edges_multiset": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "deadlines_exact": {
        "correct": 18,
        "rate": 1.0,
        "total": 18
      },
      "by_variant_joint": {
        "base": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "deadline": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        },
        "road": {
          "correct": 6,
          "rate": 1.0,
          "total": 6
        }
      },
      "road_exact": 6,
      "road_pair_success": {
        "correct": 6,
        "total": 6
      },
      "deadline_positive_retention": {
        "correct": 6,
        "total": 6
      },
      "deadline_negative_retention": {
        "correct": 12,
        "total": 12
      },
      "closure_exact_on_road": 6
    }
  }
}

- Loss values above are TRAIN quality only and are never presented as test quality.
- Invalid/truncated responses are never repaired or counted correct.
