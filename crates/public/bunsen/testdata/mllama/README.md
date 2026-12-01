# Mllama fixtures

A tiny seeded `MllamaForConditionalGeneration` (Llama 3.2 Vision's architecture) and its
answers, used by `kits::language::generation::mllama`'s toy tests: synthetic, random weights
and random inputs, written by `transformers`' own implementation
(`tools/gen_mllama_toy_fixtures.py`), so carrying no licence beyond the repository's.

| file | |
|---|---|
| `toy.safetensors` | its weights under the Hub checkpoint's names (`vision_model.*`, `multi_modal_projector.*`, `language_model.model.*`, `language_model.lm_head.weight`), and its inputs and outputs (`io.*`), float32: two prompts with one image each (1 x 2 and 2 x 2 tiles of 4; prompt 0's image after three text tokens, which see no tile), the vision encoder's output, the projected image tokens, the first cross-attention layer's output, the final hidden states and the logits, and the logits with no image |
| `toy.config.json` | its `config.json` |
| `processor.safetensors` | `transformers`' `MllamaImageProcessorPil` at 56-pixel tiles (`tools/gen_mllama_processor_fixtures.py`) over `banana.jpg` (`bunsen-test-images`) and three synthetic images (drawn by a formula the tests share): 4, 3, 2 and 4 tiles, one image not resized; `pixel_values`, `aspect_ratio_ids`, `aspect_ratio_mask` |
| `processor.json` | the canvas and fitted size of a grid of image sizes at 560-pixel tiles, and the processor's cross-attention mask over prompts with image tokens |
