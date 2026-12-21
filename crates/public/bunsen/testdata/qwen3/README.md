# Qwen3 fixtures

Two tiny seeded `Qwen3ForCausalLM`s and two tiny seeded `Qwen3MoeForCausalLM`s, and their
answers, used by `kits::language::generation::attention_lm`'s Qwen3 toy tests: synthetic, random weights and random inputs, written by
`transformers`' own implementation, so carrying no licence beyond the
repository's. And the `config.json` of each checkpoint bunsen pins, copied
from Qwen's repos (Apache-2.0), which the `hf:` config reader is tested on.

| file | |
|---|---|
| `toy.safetensors` | the toy's weights (`model.*`, `transformers` names), an `lm_head.weight` that is not the embedding, which a tied loader must not read, and inputs and outputs (`io.*`), float32 |
| `toy.config.json` | the toy's `config.json` |
| `toy_untied.safetensors` | the same for a toy whose head is its own (`tie_word_embeddings: false`): its `lm_head.weight` is the head the logits are computed through |
| `toy_untied.config.json` | the untied toy's `config.json` |
| `toy_moe.safetensors` | a Qwen3 MoE toy (three layers, the middle one dense; eight experts, two per token, `norm_topk_prob` on), its experts one tensor per expert as `save_pretrained` writes them and the published checkpoints store them; a tied head, with a stray `lm_head.weight` as `toy.safetensors` has; inputs and outputs (`io.*`; `moe0_in` and `moe0`, the first layer's MoE block input and output) |
| `toy_moe.config.json` | its `config.json` |
| `toy_moe_unnormalized.safetensors` | the same with `norm_topk_prob` off and a head of its own |
| `toy_moe_unnormalized.config.json` | its `config.json` |
| `qwen3-0.6b.config.json` | `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` |
| `qwen3-0.6b-base.config.json` | `Qwen/Qwen3-0.6B-Base` at `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` |
| `qwen3-1.7b.config.json` | `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `qwen3-1.7b-base.config.json` | `Qwen/Qwen3-1.7B-Base` at `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| `qwen3-4b.config.json` | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` |
| `qwen3-4b-base.config.json` | `Qwen/Qwen3-4B-Base` at `906bfd4b4dc7f14ee4320094d8b41684abff8539` |
| `qwen3-4b-instruct-2507.config.json` | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| `qwen3-4b-thinking-2507.config.json` | `Qwen/Qwen3-4B-Thinking-2507` at `768f209d9ea81521153ed38c47d515654e938aea` |
| `qwen3-8b.config.json` | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` |
| `qwen3-8b-base.config.json` | `Qwen/Qwen3-8B-Base` at `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| `qwen3-30b-a3b.config.json` | `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` |
| `qwen3-30b-a3b-base.config.json` | `Qwen/Qwen3-30B-A3B-Base` at `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9` |
| `qwen3-30b-a3b-instruct-2507.config.json` | `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` |
| `qwen3-30b-a3b-thinking-2507.config.json` | `Qwen/Qwen3-30B-A3B-Thinking-2507` at `144afc2f379b542fdd4e85a1fcd5e1f79112d95d` |
| `qwen3-coder-30b-a3b-instruct.config.json` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` at `b2cff646eb4bb1d68355c01b18ae02e7cf42d120` |
| `qwen3-235b-a22b.config.json` | `Qwen/Qwen3-235B-A22B` at `8efa61729e24bd65b1d152b5ab5409052aa80e65` |
| `qwen3-coder-480b-a35b-instruct.config.json` | `Qwen/Qwen3-Coder-480B-A35B-Instruct` at `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069` |
| `qwen3-4b-saferl.config.json` | `Qwen/Qwen3-4B-SafeRL` at `1b95ccb88cabaf284ffb6968719c40ae6cd4085b` |
| `qwen3guard-gen-0.6b.config.json` | `Qwen/Qwen3Guard-Gen-0.6B` at `fada3b2f655b89601929198343c94cd2f64d93cc` |
| `qwen3guard-gen-4b.config.json` | `Qwen/Qwen3Guard-Gen-4B` at `6ec42827da0c1ff11e7a49dc269d2e810d27e108` |
| `qwen3guard-gen-8b.config.json` | `Qwen/Qwen3Guard-Gen-8B` at `4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb` |

Regenerate the toys with `validation/tools/gen_qwen3_toy_fixtures.py` and the MoE toys with
`validation/tools/gen_qwen3_moe_toy_fixtures.py`; their docstrings pin the versions used.
