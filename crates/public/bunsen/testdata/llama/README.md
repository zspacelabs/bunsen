# Llama fixtures

Three tiny seeded `LlamaForCausalLM`s and their answers, used by
`kits::language::generation::llama`'s toy tests: synthetic, random weights and random inputs,
written by `transformers`' own implementation (`tools/gen_llama_toy_fixtures.py`), so carrying
no licence beyond the repository's.

| file | |
|---|---|
| `toy.safetensors` | Llama 2's shape: multi-head attention, the default rotary, a head of its own (`lm_head.weight`, which the logits are computed through); its weights (`model.*`, `transformers` names) and inputs and outputs (`io.*`), float32 |
| `toy.config.json` | its `config.json` |
| `toy_llama3.safetensors` | Llama 3.2's shape: grouped-query attention, its own head width, Llama 3.1's NTK-by-parts rotary scaling (`rope_type: llama3`) over a pretraining context of 1024, so its four frequencies fall in all three bands; a tied head, with an `lm_head.weight` that is not the embedding, which a tied loader must not read |
| `toy_llama3.config.json` | its `config.json` |
| `toy_yarn.safetensors` | `toy_llama3`'s shape under `YaRN` (factor 4 over a context of 2048, `transformers`' defaults for the rest): two frequencies kept, one blended, one divided, and its attention factor scaling the rotary tables; a head of its own |
| `toy_yarn.config.json` | its `config.json` |

The config reader's tests also hold `meta-llama/Llama-2-7b-hf`'s `config.json` (at
`01c7f73d771dfac7d292323805ebc428287df4f9`) inline.
