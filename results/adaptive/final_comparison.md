# Gen1 vs selected adapter on sealed final + OSM retest

- Generated (UTC): 2026-11-28T07:39:01Z
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit; offline flags HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1
- Prompt/decode: reused verbatim from results/labelled_benchmark/run_v2.py `infer` (T=0, max_tokens=256); only adapter_path differs.
- Caps: iters=30 (max 36), rank 8, alpha 16, batch 1, lr 1e-4, seed=11, max_seq_length=4096, <=20 GB, <=12 min/arm.

## stage
"final"

## selected
"gen2_random"

## errors
[]

## final_original_splits
{
  "test": 30
}

## final
{
  "gen1": {
    "infer": {
      "wall": 141.438,
      "info": {
        "adapter": "./results/labelled_benchmark/adapters/fresh_sft.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/final_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 30,
        "phase": "gen1_final",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.49,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 140.738
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen1_final --gold './results/adaptive/inputs/final_scored.jsonl' --split test --out './results/adaptive/gen1_final_raw.jsonl' --info './results/adaptive/gen1_final_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'"
    },
    "score": {
      "wall": 0.046,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/final_scored.jsonl' --pred './results/adaptive/gen1_final_raw.jsonl' --out './results/adaptive/gen1_final_score.json' --details-out './results/adaptive/gen1_final_details.jsonl'"
    },
    "metrics": {
      "n_rows": 30,
      "status_breakdown": {
        "ok": 30
      },
      "valid": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
      },
      "joint_exact": {
        "correct": 25,
        "rate": 0.833333,
        "total": 30
      },
      "edges_multiset": {
        "correct": 25,
        "rate": 0.833333,
        "total": 30
      },
      "deadlines_exact": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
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
        }
      },
      "road_exact": 5,
      "road_pair_success": {
        "correct": 5,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 20,
        "total": 20
      },
      "closure_exact_on_road": 5
    }
  },
  "gen2_targeted": {
    "infer": {
      "wall": 147.322,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_targeted.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/final_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 30,
        "phase": "gen2_targeted_final",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.491,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 146.253
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_targeted_final --gold './results/adaptive/inputs/final_scored.jsonl' --split test --out './results/adaptive/gen2_targeted_final_raw.jsonl' --info './results/adaptive/gen2_targeted_final_infer_info.json' --adapter './results/adaptive/adapters/gen2_targeted.safetensors'"
    },
    "score": {
      "wall": 0.044,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/final_scored.jsonl' --pred './results/adaptive/gen2_targeted_final_raw.jsonl' --out './results/adaptive/gen2_targeted_final_score.json' --details-out './results/adaptive/gen2_targeted_final_details.jsonl'"
    },
    "metrics": {
      "n_rows": 30,
      "status_breakdown": {
        "ok": 30
      },
      "valid": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
      },
      "joint_exact": {
        "correct": 26,
        "rate": 0.866667,
        "total": 30
      },
      "edges_multiset": {
        "correct": 26,
        "rate": 0.866667,
        "total": 30
      },
      "deadlines_exact": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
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
          "correct": 6,
          "rate": 0.6,
          "total": 10
        }
      },
      "road_exact": 6,
      "road_pair_success": {
        "correct": 6,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 20,
        "total": 20
      },
      "closure_exact_on_road": 6
    }
  },
  "gen2_random": {
    "infer": {
      "wall": 139.853,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_random.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./results/adaptive/inputs/final_scored.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 30,
        "phase": "gen2_random_final",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.478,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 138.673
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_random_final --gold './results/adaptive/inputs/final_scored.jsonl' --split test --out './results/adaptive/gen2_random_final_raw.jsonl' --info './results/adaptive/gen2_random_final_infer_info.json' --adapter './results/adaptive/adapters/gen2_random.safetensors'"
    },
    "score": {
      "wall": 0.043,
      "cmd": "python3 './src/evaluate.py' score --gold './results/adaptive/inputs/final_scored.jsonl' --pred './results/adaptive/gen2_random_final_raw.jsonl' --out './results/adaptive/gen2_random_final_score.json' --details-out './results/adaptive/gen2_random_final_details.jsonl'"
    },
    "metrics": {
      "n_rows": 30,
      "status_breakdown": {
        "ok": 30
      },
      "valid": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
      },
      "joint_exact": {
        "correct": 28,
        "rate": 0.933333,
        "total": 30
      },
      "edges_multiset": {
        "correct": 28,
        "rate": 0.933333,
        "total": 30
      },
      "deadlines_exact": {
        "correct": 30,
        "rate": 1.0,
        "total": 30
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
          "correct": 8,
          "rate": 0.8,
          "total": 10
        }
      },
      "road_exact": 8,
      "road_pair_success": {
        "correct": 8,
        "total": 10
      },
      "deadline_positive_retention": {
        "correct": 10,
        "total": 10
      },
      "deadline_negative_retention": {
        "correct": 20,
        "total": 20
      },
      "closure_exact_on_road": 8
    }
  }
}

## osm_retest
{
  "gen1": {
    "infer": {
      "wall": 56.909,
      "info": {
        "adapter": "./results/labelled_benchmark/adapters/fresh_sft.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./data/osm_labelled_demo/dataset.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 12,
        "phase": "gen1_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.492,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 55.893
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen1_osm --gold './data/osm_labelled_demo/dataset.jsonl' --split test --out './results/adaptive/gen1_osm_raw.jsonl' --info './results/adaptive/gen1_osm_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'"
    },
    "score": {
      "wall": 0.041,
      "cmd": "python3 './src/evaluate.py' score --gold './data/osm_labelled_demo/dataset.jsonl' --pred './results/adaptive/gen1_osm_raw.jsonl' --out './results/adaptive/gen1_osm_score.json' --details-out './results/adaptive/gen1_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 12,
      "status_breakdown": {
        "ok": 12
      },
      "valid": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "joint_exact": {
        "correct": 8,
        "rate": 0.666667,
        "total": 12
      },
      "edges_multiset": {
        "correct": 8,
        "rate": 0.666667,
        "total": 12
      },
      "deadlines_exact": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "by_variant_joint": {
        "base": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "deadline": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "road": {
          "correct": 0,
          "rate": 0.0,
          "total": 4
        }
      },
      "road_exact": 0,
      "road_pair_success": {
        "correct": 0,
        "total": 4
      },
      "deadline_positive_retention": {
        "correct": 4,
        "total": 4
      },
      "deadline_negative_retention": {
        "correct": 8,
        "total": 8
      },
      "closure_exact_on_road": 0
    }
  },
  "gen2_targeted": {
    "infer": {
      "wall": 59.34,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_targeted.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./data/osm_labelled_demo/dataset.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 12,
        "phase": "gen2_targeted_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.492,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 58.306
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_targeted_osm --gold './data/osm_labelled_demo/dataset.jsonl' --split test --out './results/adaptive/gen2_targeted_osm_raw.jsonl' --info './results/adaptive/gen2_targeted_osm_infer_info.json' --adapter './results/adaptive/adapters/gen2_targeted.safetensors'"
    },
    "score": {
      "wall": 0.04,
      "cmd": "python3 './src/evaluate.py' score --gold './data/osm_labelled_demo/dataset.jsonl' --pred './results/adaptive/gen2_targeted_osm_raw.jsonl' --out './results/adaptive/gen2_targeted_osm_score.json' --details-out './results/adaptive/gen2_targeted_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 12,
      "status_breakdown": {
        "ok": 12
      },
      "valid": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "joint_exact": {
        "correct": 8,
        "rate": 0.666667,
        "total": 12
      },
      "edges_multiset": {
        "correct": 8,
        "rate": 0.666667,
        "total": 12
      },
      "deadlines_exact": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "by_variant_joint": {
        "base": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "deadline": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "road": {
          "correct": 0,
          "rate": 0.0,
          "total": 4
        }
      },
      "road_exact": 0,
      "road_pair_success": {
        "correct": 0,
        "total": 4
      },
      "deadline_positive_retention": {
        "correct": 4,
        "total": 4
      },
      "deadline_negative_retention": {
        "correct": 8,
        "total": 8
      },
      "closure_exact_on_road": 0
    }
  },
  "gen2_random": {
    "infer": {
      "wall": 55.861,
      "info": {
        "adapter": "./results/adaptive/adapters/gen2_random.safetensors",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "failures": [],
        "gold": "./data/osm_labelled_demo/dataset.jsonl",
        "max_tokens": 256,
        "mlx_vlm_version": "0.8.1",
        "model": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
        "mx_peak_gb": 3.285,
        "n_rows": 12,
        "phase": "gen2_random_osm",
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "python": "3.14.7",
        "rss_peak_gb": 2.492,
        "split": "test",
        "temperature": 0.0,
        "wall_seconds": 54.844
      },
      "cmd": "python3 './results/labelled_benchmark/run_v2.py' infer --phase gen2_random_osm --gold './data/osm_labelled_demo/dataset.jsonl' --split test --out './results/adaptive/gen2_random_osm_raw.jsonl' --info './results/adaptive/gen2_random_osm_infer_info.json' --adapter './results/adaptive/adapters/gen2_random.safetensors'"
    },
    "score": {
      "wall": 0.041,
      "cmd": "python3 './src/evaluate.py' score --gold './data/osm_labelled_demo/dataset.jsonl' --pred './results/adaptive/gen2_random_osm_raw.jsonl' --out './results/adaptive/gen2_random_osm_score.json' --details-out './results/adaptive/gen2_random_osm_details.jsonl'"
    },
    "metrics": {
      "n_rows": 12,
      "status_breakdown": {
        "ok": 12
      },
      "valid": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "joint_exact": {
        "correct": 9,
        "rate": 0.75,
        "total": 12
      },
      "edges_multiset": {
        "correct": 9,
        "rate": 0.75,
        "total": 12
      },
      "deadlines_exact": {
        "correct": 12,
        "rate": 1.0,
        "total": 12
      },
      "by_variant_joint": {
        "base": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "deadline": {
          "correct": 4,
          "rate": 1.0,
          "total": 4
        },
        "road": {
          "correct": 1,
          "rate": 0.25,
          "total": 4
        }
      },
      "road_exact": 1,
      "road_pair_success": {
        "correct": 1,
        "total": 4
      },
      "deadline_positive_retention": {
        "correct": 4,
        "total": 4
      },
      "deadline_negative_retention": {
        "correct": 8,
        "total": 8
      },
      "closure_exact_on_road": 1
    }
  }
}

- Loss values above are TRAIN quality only and are never presented as test quality.
- Invalid/truncated responses are never repaired or counted correct.
