# Independent Russian OSM frozen-model comparison

- Generated (UTC): 2026-11-28T08:59:09Z
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit; offline flags on; M4 Pro single GPU.
- Prompt/decode reused verbatim from results/labelled_benchmark/run_v2.py infer (T=0, max_tokens=256); only adapter_path differs.
- Caps: iters=30 (max 36), rank 8, alpha 16, batch 1, lr 1e-4, seed=11, max_seq_length=4096, <=20 GB, <=12 min/arm.
- Strict equality gates (N, base, deadline, positive closures) and train/test disjointness were checked BEFORE training; no blind truncation.

## stage
"osm_frozen"

## models_frozen
true

## no_osm_in_training_or_selection
true

## osm_overlap_by_construction
"no OSM rows used in any training, normalization, selection or prompt tuning"

## errors
[]

## osm_original_splits
{
  "test": 24
}

## evaluation
{
  "gen1": {
    "infer": {
      "wall": 112.33,
      "info": {
        "adapter": "./results/labelled_benchmark/adapters/fresh_sft.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/osm_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 24,
        "phase": "gen1_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.489,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 111.667
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen1_osm --gold './results/gen3/inputs/osm_scored.jsonl' --split test --out './results/gen3/gen1_osm_raw.jsonl' --info './results/gen3/gen1_osm_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'"
    },
    "score": {
      "wall": 0.047,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/osm_scored.jsonl' --pred './results/gen3/gen1_osm_raw.jsonl' --out './results/gen3/gen1_osm_score.json' --details-out './results/gen3/gen1_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 24,
      "status_breakdown": {
        "ok": 24
      },
      "valid": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "joint_exact": {
        "correct": 19,
        "rate": 0.791667,
        "total": 24
      },
      "edges_multiset": {
        "correct": 19,
        "rate": 0.791667,
        "total": 24
      },
      "deadlines_exact": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "by_variant_joint": {
        "base": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "deadline": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "road": {
          "correct": 3,
          "rate": 0.375,
          "total": 8
        }
      },
      "pair_success_base_road": {
        "correct": 3,
        "rate": 0.375,
        "total": 8
      },
      "pair_success_base_deadline": {
        "correct": 8,
        "rate": 1.0,
        "total": 8
      },
      "triplet_all_correct": {
        "correct": 3,
        "rate": 0.375,
        "total": 8
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 0
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 0
      },
      "deadline_positive_retention": {
        "correct": 8,
        "total": 8
      },
      "deadline_negative_retention": {
        "correct": 16,
        "total": 16
      }
    }
  },
  "gen2_targeted": {
    "infer": {
      "wall": 112.429,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_targeted.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/osm_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 24,
        "phase": "gen2_targeted_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.49,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 111.376
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_targeted_osm --gold './results/gen3/inputs/osm_scored.jsonl' --split test --out './results/gen3/gen2_targeted_osm_raw.jsonl' --info './results/gen3/gen2_targeted_osm_infer_info.json' --adapter './results/adaptive/adapters/gen2_targeted.safetensors'"
    },
    "score": {
      "wall": 0.043,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/osm_scored.jsonl' --pred './results/gen3/gen2_targeted_osm_raw.jsonl' --out './results/gen3/gen2_targeted_osm_score.json' --details-out './results/gen3/gen2_targeted_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 24,
      "status_breakdown": {
        "ok": 24
      },
      "valid": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "joint_exact": {
        "correct": 18,
        "rate": 0.75,
        "total": 24
      },
      "edges_multiset": {
        "correct": 18,
        "rate": 0.75,
        "total": 24
      },
      "deadlines_exact": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "by_variant_joint": {
        "base": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "deadline": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "road": {
          "correct": 2,
          "rate": 0.25,
          "total": 8
        }
      },
      "pair_success_base_road": {
        "correct": 2,
        "rate": 0.25,
        "total": 8
      },
      "pair_success_base_deadline": {
        "correct": 8,
        "rate": 1.0,
        "total": 8
      },
      "triplet_all_correct": {
        "correct": 2,
        "rate": 0.25,
        "total": 8
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 0
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 0
      },
      "deadline_positive_retention": {
        "correct": 8,
        "total": 8
      },
      "deadline_negative_retention": {
        "correct": 16,
        "total": 16
      }
    }
  },
  "gen2_random": {
    "infer": {
      "wall": 112.955,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_random.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/osm_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 24,
        "phase": "gen2_random_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.492,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 111.794
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_random_osm --gold './results/gen3/inputs/osm_scored.jsonl' --split test --out './results/gen3/gen2_random_osm_raw.jsonl' --info './results/gen3/gen2_random_osm_infer_info.json' --adapter './results/adaptive/adapters/gen2_random.safetensors'"
    },
    "score": {
      "wall": 0.042,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/osm_scored.jsonl' --pred './results/gen3/gen2_random_osm_raw.jsonl' --out './results/gen3/gen2_random_osm_score.json' --details-out './results/gen3/gen2_random_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 24,
      "status_breakdown": {
        "ok": 24
      },
      "valid": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "joint_exact": {
        "correct": 22,
        "rate": 0.916667,
        "total": 24
      },
      "edges_multiset": {
        "correct": 22,
        "rate": 0.916667,
        "total": 24
      },
      "deadlines_exact": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "by_variant_joint": {
        "base": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "deadline": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "road": {
          "correct": 6,
          "rate": 0.75,
          "total": 8
        }
      },
      "pair_success_base_road": {
        "correct": 6,
        "rate": 0.75,
        "total": 8
      },
      "pair_success_base_deadline": {
        "correct": 8,
        "rate": 1.0,
        "total": 8
      },
      "triplet_all_correct": {
        "correct": 6,
        "rate": 0.75,
        "total": 8
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 0
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 0
      },
      "deadline_positive_retention": {
        "correct": 8,
        "total": 8
      },
      "deadline_negative_retention": {
        "correct": 16,
        "total": 16
      }
    }
  },
  "gen3_control": {
    "infer": {
      "wall": 119.373,
      "info": {
        "adapter": "./results/gen3/adapters/gen3_control.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/osm_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 24,
        "phase": "gen3_control_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.49,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 118.339
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen3_control_osm --gold './results/gen3/inputs/osm_scored.jsonl' --split test --out './results/gen3/gen3_control_osm_raw.jsonl' --info './results/gen3/gen3_control_osm_infer_info.json' --adapter './results/gen3/adapters/gen3_control.safetensors'"
    },
    "score": {
      "wall": 0.041,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/osm_scored.jsonl' --pred './results/gen3/gen3_control_osm_raw.jsonl' --out './results/gen3/gen3_control_osm_score.json' --details-out './results/gen3/gen3_control_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 24,
      "status_breakdown": {
        "ok": 22,
        "parse_error": 2
      },
      "valid": {
        "correct": 22,
        "rate": 0.916667,
        "total": 24
      },
      "joint_exact": {
        "correct": 19,
        "rate": 0.791667,
        "total": 24
      },
      "edges_multiset": {
        "correct": 19,
        "rate": 0.791667,
        "total": 24
      },
      "deadlines_exact": {
        "correct": 22,
        "rate": 0.916667,
        "total": 24
      },
      "by_variant_joint": {
        "base": {
          "correct": 8,
          "rate": 1.0,
          "total": 8
        },
        "deadline": {
          "correct": 6,
          "rate": 0.75,
          "total": 8
        },
        "road": {
          "correct": 5,
          "rate": 0.625,
          "total": 8
        }
      },
      "pair_success_base_road": {
        "correct": 5,
        "rate": 0.625,
        "total": 8
      },
      "pair_success_base_deadline": {
        "correct": 6,
        "rate": 0.75,
        "total": 8
      },
      "triplet_all_correct": {
        "correct": 4,
        "rate": 0.5,
        "total": 8
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 0
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 0
      },
      "deadline_positive_retention": {
        "correct": 6,
        "total": 8
      },
      "deadline_negative_retention": {
        "correct": 16,
        "total": 16
      }
    }
  },
  "gen3_contrast": {
    "infer": {
      "wall": 115.968,
      "info": {
        "adapter": "./results/gen3/adapters/gen3_contrast.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/gen3/inputs/osm_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 24,
        "phase": "gen3_contrast_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.491,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 114.953
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen3_contrast_osm --gold './results/gen3/inputs/osm_scored.jsonl' --split test --out './results/gen3/gen3_contrast_osm_raw.jsonl' --info './results/gen3/gen3_contrast_osm_infer_info.json' --adapter './results/gen3/adapters/gen3_contrast.safetensors'"
    },
    "score": {
      "wall": 0.041,
      "cmd": "python3 './src/evaluate.py' score --gold './results/gen3/inputs/osm_scored.jsonl' --pred './results/gen3/gen3_contrast_osm_raw.jsonl' --out './results/gen3/gen3_contrast_osm_score.json' --details-out './results/gen3/gen3_contrast_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 24,
      "status_breakdown": {
        "ok": 24
      },
      "valid": {
        "correct": 24,
        "rate": 1.0,
        "total": 24
      },
      "joint_exact": {
        "correct": 0,
        "rate": 0.0,
        "total": 24
      },
      "edges_multiset": {
        "correct": 1,
        "rate": 0.041667,
        "total": 24
      },
      "deadlines_exact": {
        "correct": 8,
        "rate": 0.333333,
        "total": 24
      },
      "by_variant_joint": {
        "base": {
          "correct": 0,
          "rate": 0.0,
          "total": 8
        },
        "deadline": {
          "correct": 0,
          "rate": 0.0,
          "total": 8
        },
        "road": {
          "correct": 0,
          "rate": 0.0,
          "total": 8
        }
      },
      "pair_success_base_road": {
        "correct": 0,
        "rate": 0.0,
        "total": 8
      },
      "pair_success_base_deadline": {
        "correct": 0,
        "rate": 0.0,
        "total": 8
      },
      "triplet_all_correct": {
        "correct": 0,
        "rate": 0.0,
        "total": 8
      },
      "both_positive_roads_exact": {
        "correct": 0,
        "total": 0
      },
      "both_positive_roads_closure_exact": {
        "correct": 0,
        "total": 0
      },
      "deadline_positive_retention": {
        "correct": 8,
        "total": 8
      },
      "deadline_negative_retention": {
        "correct": 0,
        "total": 16
      }
    }
  }
}

- Train loss is train quality only, never test quality.
- Invalid/truncated outputs are never repaired or counted correct.
