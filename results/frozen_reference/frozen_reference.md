# Frozen base reference

- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit (no adapter).
- Inputs: exact read-only copies `results/gen3/inputs/test_scored.jsonl` (40) and `osm_scored.jsonl` (24); IDs verified against prior gen3 raw files.
- Decode: run_v2.py infer verbatim: apply_chat_template(num_images=1); mlx_generate(max_tokens=256, temperature=0.0, verbose=False)

## synthetic
{
  "id_evidence": {
    "n_current": 40,
    "n_prior": 40,
    "same_order_and_ids": true,
    "same_set": true
  },
  "infer_wall": 233.177,
  "infer_peak_gb": 2.882,
  "metrics": {
    "n_rows": 40,
    "status_breakdown": {
      "parse_error": 35,
      "ok": 5
    },
    "valid": {
      "correct": 5,
      "rate": 0.125,
      "total": 40
    },
    "joint_exact": {
      "correct": 1,
      "rate": 0.025,
      "total": 40
    },
    "edges_multiset": {
      "correct": 3,
      "rate": 0.075,
      "total": 40
    },
    "deadlines_exact": {
      "correct": 2,
      "rate": 0.05,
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
        "correct": 1,
        "rate": 0.1,
        "total": 10
      },
      "road_shift": {
        "correct": 0,
        "rate": 0.0,
        "total": 10
      }
    },
    "road_exact": 1,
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
    "deadline_positive_retention": {
      "correct": 0,
      "total": 10
    },
    "deadline_negative_retention": {
      "correct": 2,
      "total": 30
    }
  }
}

## osm
{
  "id_evidence": {
    "n_current": 24,
    "n_prior": 24,
    "same_order_and_ids": true,
    "same_set": true
  },
  "infer_wall": 136.031,
  "infer_peak_gb": 2.882,
  "metrics": {
    "n_rows": 24,
    "status_breakdown": {
      "parse_error": 17,
      "ok": 7
    },
    "valid": {
      "correct": 7,
      "rate": 0.291667,
      "total": 24
    },
    "joint_exact": {
      "correct": 1,
      "rate": 0.041667,
      "total": 24
    },
    "edges_multiset": {
      "correct": 3,
      "rate": 0.125,
      "total": 24
    },
    "deadlines_exact": {
      "correct": 4,
      "rate": 0.166667,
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
        "correct": 1,
        "rate": 0.125,
        "total": 8
      }
    },
    "road_exact": 1,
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
    "deadline_positive_retention": {
      "correct": 2,
      "total": 8
    },
    "deadline_negative_retention": {
      "correct": 2,
      "total": 16
    }
  }
}
