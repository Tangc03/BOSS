# Data

## `geneval2.jsonl`

The 800 GenEval-2 compositional prompts used in the paper, one JSON object per
line, in the order that defines `prompt_idx` (0-based line number):

| field        | type              | meaning                                                        |
|--------------|-------------------|----------------------------------------------------------------|
| `prompt`     | string            | the text prompt given to the generator                          |
| `vqa_list`   | list of `[q, a]`  | atomic verification questions and their expected answers        |
| `skills`     | list of string    | per-question skill label, aligned with `vqa_list`               |
| `atom_count` | int               | number of atomic constraints (informational)                     |

`skills` uses the four labels of the paper's per-skill analysis:
`position`, `count`, `attribute`, `object`.

Example:

```json
{"prompt": "a green backpack and a pig",
 "atom_count": 3,
 "vqa_list": [["How many backpacks are in the image?", "one"],
              ["Is the backpack green?", "Yes"],
              ["Are there any backpacks in the image?", "Yes"],
              ["How many pigs are in the image?", "one"],
              ["Are there any pigs in the image?", "Yes"]],
 "skills": ["count", "attribute", "object", "count", "object"]}
```

Every driver (`scripts/run_janus.py`, `scripts/run_uniar.py`) and every analysis
script reads this file through `boss.io_utils.load_prompts`, so
`--prompts_path` can point at any file with the same schema (for example a
subset, or a different benchmark with an analogous VQA decomposition).

## Provenance

GenEval-2: Kamath et al., *GenEval 2: A Unified Benchmark for Evaluating
Text-to-Image Models* (2025).  The file shipped here is the prompt set with the
atomic VQA decomposition used throughout the paper; it is identical to the
`geneval2_data.jsonl` used in the experiments.
