#!/usr/bin/env python3
"""Generate the Llama 3.2 Vision (Mllama) validation fixtures.

Run once per checkpoint change; commit the outputs.

    /tmp/venv/bin/python -I validation/tools/gen_mllama_fixtures.py ROW=HF_DIR ...

Each `HF_DIR` holds a row's files under their repo names (`config.json`, the safetensors,
`tokenizer.json`, `tokenizer_config.json`, `preprocessor_config.json`, ...).

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, torch 2.14.1+cpu, pillow 13.0.0

`transformers`' own `MllamaForConditionalGeneration` and `MllamaProcessor` (its PIL image
processor), on the CPU, eager attention.

`transformers_vision.json`
    For `llama-3.2-11b-vision-instruct`: one user turn, `banana.jpg` (from
    `bunsen-test-images`) and a question, rendered by the row's chat template and processed:
    the prompt text and ids, the image's tile arrangement (`aspect_ratio_ids`, `num_tiles`),
    a record of `pixel_values` (its shape, sums and an even sample), the image as the
    processor resizes it (`banana.ROW.png`, beside the JSON: its processing, with nothing
    to resize, is `pixel_values` exactly, which a check of the model alone feeds it), and,
    in float32 and in
    bfloat16, a greedy decode through the model's own KV cache: the ids, their text, each
    step's top-2 margin, and a record of the prefill's last-position logits; the bfloat16
    decode also records how far its prefill logits are from float32's.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, MllamaForConditionalGeneration

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/llama-model-validation/testdata"
IMAGES = ROOT / "crates/dev/bunsen-test-images/testdata"

N_RECORDED = 2048
IMAGE = "banana.jpg"
QUESTION = "What is in this image? Answer in one sentence."
NEW_TOKENS = 24
ROWS = ["llama-3.2-11b-vision-instruct"]


def record(x) -> dict:
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    stride = max(1, flat.size // N_RECORDED)
    return {
        "shape": list(np.shape(x)),
        "sum": float(flat.sum()),
        "abs_sum": float(np.abs(flat).sum()),
        "stride": stride,
        "samples": [float(v) for v in flat[::stride]],
    }


def decode(model, tok, inputs: dict, new_tokens: int) -> tuple[dict, np.ndarray]:
    """A greedy decode of `new_tokens` through `model`'s own KV cache, as `generate` steps
    it (each new token's cross-attention row its prompt's last), and the prefill's whole
    last-position logits, as float32."""
    ids, margins = [], []
    cross = inputs["cross_attention_mask"]
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
        last = out.logits[0, -1].float()
        last_logits = last.numpy()[None]
        past = out.past_key_values
        for _ in range(new_tokens):
            top = torch.topk(last, 2)
            ids.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            out = model(
                input_ids=torch.tensor([[ids[-1]]]),
                cross_attention_mask=cross[:, -1:],
                past_key_values=past,
                use_cache=True,
            )
            last, past = out.logits[0, -1].float(), out.past_key_values
    return {"ids": ids, "text": tok.decode(ids), "margins": margins,
            "last_logits": record(last_logits)}, last_logits


def write_vision(dirs: dict) -> None:
    vision = {}
    for row in ROWS:
        processor = AutoProcessor.from_pretrained(dirs[row])
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": QUESTION}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        image = Image.open(IMAGES / IMAGE).convert("RGB")
        inputs = processor(images=image, text=prompt, add_special_tokens=False,
                           return_tensors="pt")
        num_tiles = inputs.pop("num_tiles", None)
        ip = processor.image_processor
        resized, _ = ip.resize(np.asarray(image).transpose(2, 0, 1), size=ip.size,
                               max_image_tiles=ip.max_image_tiles, resample=ip.resample)
        resized_name = f"{pathlib.Path(IMAGE).stem}.{row}.png"
        Image.fromarray(np.ascontiguousarray(resized.transpose(1, 2, 0))).save(
            OUT / resized_name, optimize=True)
        again = ip(images=Image.open(OUT / resized_name).convert("RGB"),
                   return_tensors="pt")["pixel_values"]
        assert torch.equal(again, inputs["pixel_values"]), "the resized image's pixels differ"
        entry = {
            "image": IMAGE,
            "resized_image": resized_name,
            "question": QUESTION,
            "prompt": prompt,
            "prompt_ids": inputs["input_ids"][0].tolist(),
            "aspect_ratio_ids": inputs["aspect_ratio_ids"].tolist(),
            "aspect_ratio_mask": inputs["aspect_ratio_mask"].tolist(),
            "pixel_values": record(inputs["pixel_values"].numpy()),
        }
        if num_tiles is not None:
            entry["num_tiles"] = num_tiles
        for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            model = MllamaForConditionalGeneration.from_pretrained(
                dirs[row], dtype=dtype, attn_implementation="eager").eval()
            step = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
            greedy, last = decode(model, processor.tokenizer, step, NEW_TOKENS)
            del model
            entry[name] = greedy
            entry[f"_{name}_last"] = last
            print(row, name, greedy["text"][:80].replace("\n", " "), "| min margin",
                  min(greedy["margins"]))
        entry["bf16"]["f32_last_logits_max_abs"] = float(
            np.abs(entry.pop("_f32_last") - entry.pop("_bf16_last")).max())
        print(row, "bf16 vs f32 prefill logits, max abs",
              entry["bf16"]["f32_last_logits_max_abs"])
        vision[row] = entry
    (OUT / "transformers_vision.json").write_text(json.dumps(vision, ensure_ascii=False) + "\n")


def main() -> None:
    dirs = {row: pathlib.Path(d) for row, d in (arg.split("=", 1) for arg in sys.argv[1:])}
    unknown = set(dirs) - set(ROWS)
    assert not unknown, f"not a fixture row: {sorted(unknown)}"
    if all(row in dirs for row in ROWS):
        write_vision(dirs)


if __name__ == "__main__":
    main()
