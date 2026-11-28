# Gen3 matched-arm synthetic comparison

- Generated (UTC): 2026-11-28T08:47:30Z
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit; offline flags on; M4 Pro single GPU.
- Prompt/decode reused verbatim from results/labelled_benchmark/run_v2.py infer (T=0, max_tokens=256); only adapter_path differs.
- Caps: iters=30 (max 36), rank 8, alpha 16, batch 1, lr 1e-4, seed=11, max_seq_length=4096, <=20 GB, <=12 min/arm.
- Strict equality gates (N, base, deadline, positive closures) and train/test disjointness were checked BEFORE training; no blind truncation.

## stage
"synthetic"

## osm_access
"NONE"

## errors
[]

## input_validation
{
  "osm_access": "NONE in this stage",
  "starting_adapter": "./results/adaptive/adapters/gen2_random.safetensors",
  "policy": "strict equality gates; NO blind truncation",
  "train_control": {
    "path": "./data/contrast_gen3/train_control/dataset.jsonl",
    "rows": 45,
    "variants": {
      "base": 12,
      "road": 21,
      "deadline": 12
    },
    "splits": {
      "train": 45
    },
    "groups": 21,
    "missing_fields": [],
    "bad_target": [],
    "missing_images": []
  },
  "train_contrast": {
    "path": "./data/contrast_gen3/train_contrast/dataset.jsonl",
    "rows": 45,
    "variants": {
      "base": 12,
      "road": 12,
      "road_shift": 9,
      "deadline": 12
    },
    "splits": {
      "train": 45
    },
    "groups": 12,
    "missing_fields": [],
    "bad_target": [],
    "missing_images": []
  },
  "test": {
    "path": "./data/contrast_gen3/test/dataset.jsonl",
    "rows": 40,
    "variants": {
      "base": 10,
      "road": 10,
      "road_shift": 10,
      "deadline": 10
    },
    "splits": {
      "test": 40
    },
    "groups": 10,
    "missing_fields": [],
    "bad_target": [],
    "missing_images": []
  },
  "arm_counts": {
    "control": {
      "total": 45,
      "base_rows": 12,
      "road_rows": 21,
      "road_shift_rows": 0,
      "deadline_rows": 12,
      "positive_closure_rows": 21,
      "variants": {
        "base": 12,
        "road": 21,
        "deadline": 12
      }
    },
    "contrast": {
      "total": 45,
      "base_rows": 12,
      "road_rows": 12,
      "road_shift_rows": 9,
      "deadline_rows": 12,
      "positive_closure_rows": 21,
      "variants": {
        "base": 12,
        "road": 12,
        "road_shift": 9,
        "deadline": 12
      }
    }
  },
  "strict_equality_checks": {
    "total": {
      "equal": true,
      "control": 45,
      "contrast": 45
    },
    "base_rows": {
      "equal": true,
      "control": 12,
      "contrast": 12
    },
    "deadline_rows": {
      "equal": true,
      "control": 12,
      "contrast": 12
    },
    "positive_closure_rows": {
      "equal": true,
      "control": 21,
      "contrast": 21
    }
  },
  "train_test_district_overlap": [],
  "train_test_pair_overlap": [],
  "optional_test_stratification": {
    "available": true,
    "manifest": "./data/contrast_gen3/test/manifest.json",
    "groups": 10,
    "group_keys": [
      "candidate_index",
      "closed_edge",
      "consequence_type",
      "control_only",
      "district_id",
      "effect_closed",
      "effect_shifted",
      "layout_type",
      "matched_effect_class",
      "matched_layout",
      "matched_shifted_group",
      "missed_gap",
      "pair_id",
      "seed",
      "shared_node",
      "shifted_edge",
      "variants"
    ],
    "scope": "test-group description only; NOT used for training, selection or prompt tuning"
  }
}

## optional_test_stratification
{
  "available": true,
  "manifest": "./data/contrast_gen3/test/manifest.json",
  "groups": 10,
  "group_keys": [
    "candidate_index",
    "closed_edge",
    "consequence_type",
    "control_only",
    "district_id",
    "effect_closed",
    "effect_shifted",
    "layout_type",
    "matched_effect_class",
    "matched_layout",
    "matched_shifted_group",
    "missed_gap",
    "pair_id",
    "seed",
    "shared_node",
    "shifted_edge",
    "variants"
  ],
  "scope": "test-group description only; NOT used for training, selection or prompt tuning"
}

## arm_data
{
  "control": {
    "source": "./data/contrast_gen3/train_control/dataset.jsonl",
    "rows": 45,
    "rows_used": 45,
    "truncated": false,
    "train_ids": [
      "contrast-g3-c-001-road",
      "contrast-g3-c-002-road",
      "contrast-g3-c-003-road",
      "contrast-g3-c-004-road",
      "contrast-g3-c-005-road",
      "contrast-g3-c-006-road",
      "contrast-g3-c-007-road",
      "contrast-g3-c-008-road",
      "contrast-g3-c-009-road",
      "contrast-g3-t-001-base",
      "contrast-g3-t-001-deadline",
      "contrast-g3-t-001-road",
      "contrast-g3-t-002-base",
      "contrast-g3-t-002-deadline",
      "contrast-g3-t-002-road",
      "contrast-g3-t-003-base",
      "contrast-g3-t-003-deadline",
      "contrast-g3-t-003-road",
      "contrast-g3-t-004-base",
      "contrast-g3-t-004-deadline",
      "contrast-g3-t-004-road",
      "contrast-g3-t-005-base",
      "contrast-g3-t-005-deadline",
      "contrast-g3-t-005-road",
      "contrast-g3-t-006-base",
      "contrast-g3-t-006-deadline",
      "contrast-g3-t-006-road",
      "contrast-g3-t-007-base",
      "contrast-g3-t-007-deadline",
      "contrast-g3-t-007-road",
      "contrast-g3-t-008-base",
      "contrast-g3-t-008-deadline",
      "contrast-g3-t-008-road",
      "contrast-g3-t-009-base",
      "contrast-g3-t-009-deadline",
      "contrast-g3-t-009-road",
      "contrast-g3-t-010-base",
      "contrast-g3-t-010-deadline",
      "contrast-g3-t-010-road",
      "contrast-g3-t-011-base",
      "contrast-g3-t-011-deadline",
      "contrast-g3-t-011-road",
      "contrast-g3-t-012-base",
      "contrast-g3-t-012-deadline",
      "contrast-g3-t-012-road"
    ],
    "counts": {
      "total": 45,
      "base_rows": 12,
      "road_rows": 21,
      "road_shift_rows": 0,
      "deadline_rows": 12,
      "positive_closure_rows": 21,
      "variants": {
        "road": 21,
        "base": 12,
        "deadline": 12
      }
    },
    "sft_dir": "./results/gen3/sft/control",
    "export_wall": 0.037
  },
  "contrast": {
    "source": "./data/contrast_gen3/train_contrast/dataset.jsonl",
    "rows": 45,
    "rows_used": 45,
    "truncated": false,
    "train_ids": [
      "contrast-g3-t-001-base",
      "contrast-g3-t-001-deadline",
      "contrast-g3-t-001-road",
      "contrast-g3-t-001-road_shift",
      "contrast-g3-t-002-base",
      "contrast-g3-t-002-deadline",
      "contrast-g3-t-002-road",
      "contrast-g3-t-002-road_shift",
      "contrast-g3-t-003-base",
      "contrast-g3-t-003-deadline",
      "contrast-g3-t-003-road",
      "contrast-g3-t-003-road_shift",
      "contrast-g3-t-004-base",
      "contrast-g3-t-004-deadline",
      "contrast-g3-t-004-road",
      "contrast-g3-t-004-road_shift",
      "contrast-g3-t-005-base",
      "contrast-g3-t-005-deadline",
      "contrast-g3-t-005-road",
      "contrast-g3-t-005-road_shift",
      "contrast-g3-t-006-base",
      "contrast-g3-t-006-deadline",
      "contrast-g3-t-006-road",
      "contrast-g3-t-006-road_shift",
      "contrast-g3-t-007-base",
      "contrast-g3-t-007-deadline",
      "contrast-g3-t-007-road",
      "contrast-g3-t-008-base",
      "contrast-g3-t-008-deadline",
      "contrast-g3-t-008-road",
      "contrast-g3-t-008-road_shift",
      "contrast-g3-t-009-base",
      "contrast-g3-t-009-deadline",
      "contrast-g3-t-009-road",
      "contrast-g3-t-010-base",
      "contrast-g3-t-010-deadline",
      "contrast-g3-t-010-road",
      "contrast-g3-t-011-base",
      "contrast-g3-t-011-deadline",
      "contrast-g3-t-011-road",
      "contrast-g3-t-011-road_shift",
      "contrast-g3-t-012-base",
      "contrast-g3-t-012-deadline",
      "contrast-g3-t-012-road",
      "contrast-g3-t-012-road_shift"
    ],
    "counts": {
      "total": 45,
      "base_rows": 12,
      "road_rows": 12,
      "road_shift_rows": 9,
      "deadline_rows": 12,
      "positive_closure_rows": 21,
      "variants": {
        "base": 12,
        "deadline": 12,
        "road": 12,
        "road_shift": 9
      }
    },
    "sft_dir": "./results/gen3/sft/contrast",
    "export_wall": 0.035
  }
}

## matched_n
45

## training
{
  "control": {
    "arm": "control",
    "exit": 0,
    "wall": 254.542,
    "adapter_exists": true,
    "adapter_bytes": 34913190,
    "train_points": [
      [
        5,
        0.009407728478528452
      ],
      [
        10,
        0.2636364565955268
      ],
      [
        15,
        0.1230389674504598
      ],
      [
        20,
        0.004711092990121723
      ],
      [
        25,
        0.0011795253554979961
      ],
      [
        30,
        0.10791097005208333
      ]
    ],
    "max_active_gb": 3.654,
    "max_peak_gb": 19.647709548,
    "cmd": "python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/gen3/sft/control' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 30 --max-seq-length 4096 --max-iters 36 --max-minutes 12 --max-memory-gb 20 --seed 11 --resume-adapter-file './results/adaptive/adapters/gen2_random.safetensors' --progress-file './results/gen3/progress_gen3_control.jsonl' --adapter-file './results/gen3/adapters/gen3_control.safetensors'"
  },
  "contrast": {
    "arm": "contrast",
    "exit": 0,
    "wall": 251.608,
    "adapter_exists": true,
    "adapter_bytes": 34913190,
    "train_points": [
      [
        5,
        0.006911875113196995
      ],
      [
        10,
        0.0006120758545067576
      ],
      [
        15,
        0.09665924972958034
      ],
      [
        20,
        0.02078568199534475
      ],
      [
        25,
        0.5203853352864584
      ],
      [
        30,
        0.33157941182454426
      ]
    ],
    "max_active_gb": 3.654,
    "max_peak_gb": 19.647709788,
    "cmd": "python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/gen3/sft/contrast' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 30 --max-seq-length 4096 --max-iters 36 --max-minutes 12 --max-memory-gb 20 --seed 11 --resume-adapter-file './results/adaptive/adapters/gen2_random.safetensors' --progress-file './results/gen3/progress_gen3_contrast.jsonl' --adapter-file './results/gen3/adapters/gen3_contrast.safetensors'"
  }
}

## test_original_splits
{
  "test": 40
}

## evaluation
{
  "gen2_random": {
    "infer": {
      "wall": 185.849,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_random.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/test_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 40,
        "phase": "gen2_random_synthetic",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.49,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 184.821
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_random_synthetic --gold './results/gen3/inputs/test_scored.jsonl' --split test --out './results/gen3/gen2_random_synthetic_raw.jsonl' --info './results/gen3/gen2_random_synthetic_infer_info.json' --adapter './results/adaptive/adapters/gen2_random.safetensors'"
    },
    "score": {
      "wall": 0.035,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/test_scored.jsonl' --pred './results/gen3/gen2_random_synthetic_raw.jsonl' --out './results/gen3/gen2_random_synthetic_score.json' --details-out './results/gen3/gen2_random_synthetic_details.jsonl'"
    },
    "metrics": {
      "n_rows": 40,
      "status_breakdown": {
        "ok": 40
      },
      "valid": {
        "correct": 40,
        "rate": 1.0,
        "total": 40
      },
      "joint_exact": {
        "correct": 34,
        "rate": 0.85,
        "total": 40
      },
      "edges_multiset": {
        "correct": 34,
        "rate": 0.85,
        "total": 40
      },
      "deadlines_exact": {
        "correct": 40,
        "rate": 1.0,
        "total": 40
      },
      "by_variant_joint": {
        "base": {
          "correct": 10,
          "rate": 1.0,
          "total": 10
        },
        "deadline": {
          "correct": 10,
          "rate": 1.0,
          "total": 10
        },
        "road": {
          "correct": 5,
          "rate": 0.5,
          "total": 10
        },
        "road_shift": {
          "correct": 9,
          "rate": 0.9,
          "total": 10
        }
      },
      "pair_success_base_road": {
        "correct": 5,
        "rate": 0.5,
        "total": 10
      },
      "pair_success_base_deadline": {
        "correct": 10,
        "rate": 1.0,
        "total": 10
      },
      "triplet_all_correct": {
        "correct": 5,
        "rate": 0.5,
        "total": 10
      },
      "both_positive_roads_exact": {
        "correct": 4,
        "total": 10
      },
      "both_positive_roads_closure_exact": {
        "correct": 4,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 30,
        "total": 30
      }
    }
  },
  "gen3_control": {
    "infer": {
      "wall": 184.866,
      "info": {
        "adapter": "./results/gen3/adapters/gen3_control.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/test_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 40,
        "phase": "gen3_control_synthetic",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.487,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 184.152
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen3_control_synthetic --gold './results/gen3/inputs/test_scored.jsonl' --split test --out './results/gen3/gen3_control_synthetic_raw.jsonl' --info './results/gen3/gen3_control_synthetic_infer_info.json' --adapter './results/gen3/adapters/gen3_control.safetensors'"
    },
    "score": {
      "wall": 0.037,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/test_scored.jsonl' --pred './results/gen3/gen3_control_synthetic_raw.jsonl' --out './results/gen3/gen3_control_synthetic_score.json' --details-out './results/gen3/gen3_control_synthetic_details.jsonl'"
    },
    "metrics": {
      "n_rows": 40,
      "status_breakdown": {
        "ok": 31,
        "schema_error": 9
      },
      "valid": {
        "correct": 31,
        "rate": 0.775,
        "total": 40
      },
      "joint_exact": {
        "correct": 30,
        "rate": 0.75,
        "total": 40
      },
      "edges_multiset": {
        "correct": 30,
        "rate": 0.75,
        "total": 40
      },
      "deadlines_exact": {
        "correct": 31,
        "rate": 0.775,
        "total": 40
      },
      "by_variant_joint": {
        "base": {
          "correct": 10,
          "rate": 1.0,
          "total": 10
        },
        "deadline": {
          "correct": 10,
          "rate": 1.0,
          "total": 10
        },
        "road": {
          "correct": 4,
          "rate": 0.4,
          "total": 10
        },
        "road_shift": {
          "correct": 6,
          "rate": 0.6,
          "total": 10
        }
      },
      "pair_success_base_road": {
        "correct": 4,
        "rate": 0.4,
        "total": 10
      },
      "pair_success_base_deadline": {
        "correct": 10,
        "rate": 1.0,
        "total": 10
      },
      "triplet_all_correct": {
        "correct": 4,
        "rate": 0.4,
        "total": 10
      },
      "both_positive_roads_exact": {
        "correct": 4,
        "total": 10
      },
      "both_positive_roads_closure_exact": {
        "correct": 4,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 21,
        "total": 30
      }
    }
  },
  "gen3_contrast": {
    "infer": {
      "wall": 187.655,
      "info": {
        "adapter": "./results/gen3/adapters/gen3_contrast.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/test_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 40,
        "phase": "gen3_contrast_synthetic",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.491,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 186.953
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen3_contrast_synthetic --gold './results/gen3/inputs/test_scored.jsonl' --split test --out './results/gen3/gen3_contrast_synthetic_raw.jsonl' --info './results/gen3/gen3_contrast_synthetic_infer_info.json' --adapter './results/gen3/adapters/gen3_contrast.safetensors'"
    },
    "score": {
      "wall": 0.034,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/test_scored.jsonl' --pred './results/gen3/gen3_contrast_synthetic_raw.jsonl' --out './results/gen3/gen3_contrast_synthetic_score.json' --details-out './results/gen3/gen3_contrast_synthetic_details.jsonl'"
    },
    "metrics": {
      "n_rows": 40,
      "status_breakdown": {
        "ok": 38,
        "parse_error": 2
      },
      "valid": {
        "correct": 38,
        "rate": 0.95,
        "total": 40
      },
      "joint_exact": {
        "correct": 0,
        "rate": 0.0,
        "total": 40
      },
      "edges_multiset": {
        "correct": 7,
        "rate": 0.175,
        "total": 40
      },
      "deadlines_exact": {
        "correct": 10,
        "rate": 0.25,
        "total": 40
      },
      "by_variant_joint": {
        "base": {
          "correct": 0,
          "rate": 0.0,
          "total": 10
        },
        "deadline": {
          "correct": 0,
          "rate": 0.0,
          "total": 10
        },
        "road": {
          "correct": 0,
          "rate": 0.0,
          "total": 10
        },
        "road_shift": {
          "correct": 0,
          "rate": 0.0,
          "total": 10
        }
      },
      "pair_success_base_road": {
        "correct": 0,
        "rate": 0.0,
        "total": 10
      },
      "pair_success_base_deadline": {
        "correct": 0,
        "rate": 0.0,
        "total": 10
      },
      "triplet_all_correct": {
        "correct": 0,
        "rate": 0.0,
        "total": 10
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 10
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 0,
        "total": 30
      }
    }
  }
}

- Train loss is train quality only, never test quality.
- Invalid/truncated outputs are never repaired or counted correct.
