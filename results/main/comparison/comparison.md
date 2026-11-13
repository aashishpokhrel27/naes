# Main-table manuscript comparison

Delta is observed minus manuscript, in percentage points. Matching means equality after rounding to the manuscript’s one decimal. Original-caption retrieval is repeated across matched CLIP and NAES rows.

| Task | Cells | Matching | Maximum absolute difference |
|---|---:|---:|---:|
| MCQ | 48 | 41 | 0.1000 |
| Retrieval | 32 | 29 | 0.1000 |

## Cells that differ at manuscript precision

| Task | Backbone | Dataset | Method | Metric | Paper | Observed | Delta |
|---|---|---|---|---|---:|---:|---:|
| MCQ | openai | COCO-MCQ | CLIP (matched) | Hyb | 39.3 | 39.200000 | -0.100000 |
| MCQ | openai | COCO-MCQ | CLIP (matched) | Overall | 39.3 | 39.200000 | -0.100000 |
| MCQ | openai | COCO-MCQ | NAES (independent) | Hyb | 65.8 | 65.700000 | -0.100000 |
| MCQ | openai | COCO-MCQ | NAES (conditioned) | Neg.-only | 84.5 | 84.400000 | -0.100000 |
| MCQ | openai | VOC-MCQ | CLIP (matched) | Pos | 82.6 | 82.700000 | +0.100000 |
| MCQ | openai | VOC-MCQ | CLIP (matched) | Hyb | 59.0 | 58.900000 | -0.100000 |
| MCQ | laion | COCO-MCQ | CLIP (matched) | Hyb | 14.9 | 14.800000 | -0.100000 |
| Retrieval | openai | MSR-VTT | CLIP (matched) | R@1 | 29.0 | 29.100000 | +0.100000 |
| Retrieval | openai | MSR-VTT | NAES (independent) | R@1 | 29.0 | 29.100000 | +0.100000 |
| Retrieval | laion | MSR-VTT | CLIP (matched) | R-Neg@5 | 48.2 | 48.100000 | -0.100000 |

Execution and aggregate agreement do not establish clean-download reproducibility. Inspect protocol.json, gate_moments.csv, saved per-query outputs, and remaining mismatches. The manuscript and computed results were not modified.
