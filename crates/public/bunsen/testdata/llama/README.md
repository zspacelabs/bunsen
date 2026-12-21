# Llama fixtures

Three tiny seeded `LlamaForCausalLM`s and their answers, used by
`kits::language::generation::attention_lm`'s Llama toy tests: synthetic, random weights and random inputs,
written by `transformers`' own implementation (`validation/tools/gen_llama_toy_fixtures.py`), so carrying
no licence beyond the repository's. And the `config.json` of each checkpoint bunsen pins, copied
from Meta's `meta-llama/` repos (each under its Llama Community License), which the catalog's
rows are tested against.

| file | |
|---|---|
| `toy.safetensors` | Llama 2's shape: multi-head attention, the default rotary, a head of its own (`lm_head.weight`, which the logits are computed through); its weights (`model.*`, `transformers` names) and inputs and outputs (`io.*`), float32 |
| `toy.config.json` | its `config.json` |
| `toy_llama3.safetensors` | Llama 3.2's shape: grouped-query attention, its own head width, Llama 3.1's NTK-by-parts rotary scaling (`rope_type: llama3`) over a pretraining context of 1024, so its four frequencies fall in all three bands; a tied head, with an `lm_head.weight` that is not the embedding, which a tied loader must not read |
| `toy_llama3.config.json` | its `config.json` |
| `toy_yarn.safetensors` | `toy_llama3`'s shape under `YaRN` (factor 4 over a context of 2048, `transformers`' defaults for the rest): two frequencies kept, one blended, one divided, and its attention factor scaling the rotary tables; a head of its own |
| `toy_yarn.config.json` | its `config.json` |
| `llama-2-7b.config.json` | `meta-llama/Llama-2-7b-hf` at `01c7f73d771dfac7d292323805ebc428287df4f9` |
| `llama-2-7b-chat.config.json` | `meta-llama/Llama-2-7b-chat-hf` at `f5db02db724555f92da89c216ac04704f23d4590` |
| `llama-2-13b.config.json` | `meta-llama/Llama-2-13b-hf` at `5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` |
| `llama-2-13b-chat.config.json` | `meta-llama/Llama-2-13b-chat-hf` at `a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8` |
| `llama-3-8b.config.json` | `meta-llama/Meta-Llama-3-8B` at `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920` |
| `llama-3-8b-instruct.config.json` | `meta-llama/Meta-Llama-3-8B-Instruct` at `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| `llama-3.1-8b.config.json` | `meta-llama/Llama-3.1-8B` at `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| `llama-3.1-8b-instruct.config.json` | `meta-llama/Llama-3.1-8B-Instruct` at `0e9e39f249a16976918f6564b8830bc894c89659` |
| `llama-3.2-1b.config.json` | `meta-llama/Llama-3.2-1B` at `4e20de362430cd3b72f300e6b0f18e50e7166e08` |
| `llama-3.2-1b-instruct.config.json` | `meta-llama/Llama-3.2-1B-Instruct` at `9213176726f574b556790deb65791e0c5aa438b6` |
| `llama-3.2-3b.config.json` | `meta-llama/Llama-3.2-3B` at `13afe5124825b4f3751f836b40dafda64c1ed062` |
| `llama-3.2-3b-instruct.config.json` | `meta-llama/Llama-3.2-3B-Instruct` at `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| `llama-guard-3-1b.config.json` | `meta-llama/Llama-Guard-3-1B` at `acf7aafa60f0410f8f42b1fa35e077d705892029` |
| `llama-guard-3-8b.config.json` | `meta-llama/Llama-Guard-3-8B` at `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425` |

The config reader's tests also hold `meta-llama/Llama-2-7b-hf`'s `config.json` (at
`01c7f73d771dfac7d292323805ebc428287df4f9`) inline.
