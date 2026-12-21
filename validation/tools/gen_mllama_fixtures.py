#!/usr/bin/env python3
"""Generate the Llama 3.2 Vision (Mllama) validation fixtures.

Run once per checkpoint change; commit the outputs.

    /tmp/venv/bin/python -I validation/tools/gen_mllama_fixtures.py [OUTPUT...] ROW=HF_DIR ...

Each `HF_DIR` holds a row's files under their repo names (`config.json`, the safetensors,
`tokenizer.json`, `tokenizer_config.json`, `preprocessor_config.json`, ...). `OUTPUT`s name
what to write, `vision` and `chat` (`chat.json` and `chat_replies.json`); none, both. Each is
written when every row it needs is given.

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, torch 2.14.1+cpu, pillow 13.0.0

`transformers`' own `MllamaForConditionalGeneration` and `MllamaProcessor` (its PIL image
processor), on the CPU, eager attention. Every chat template renders at a fixed date, `NOW`
(Llama 3.2's), as `gen_llama_fixtures.py`'s do: its template dates its system turn by
`strftime_now`, which `transformers` takes from the clock; passed as a template argument, the
fixed one is used instead, as bunsen's renders under `ChatTemplate::with_now`. A user's or
assistant's content is a list of typed parts (a text message's one part), as the Vision
template reads it and bunsen's row names it (`message_content: parts`); a system turn's is a
string, as `transformers`' callers pass it and the template reads it
(`messages[0]['content']|trim`).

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
`chat.json`
    For each of `CHAT_ROWS`: `templates`, the text `CONVERSATIONS` (a system turn among them)
    under each `add_generation_prompt`, each with the text the row's template renders
    (`apply_chat_template`, at `NOW`) and its ids (no special tokens added: the template
    writes `<|begin_of_text|>`); and `now`, `NOW` as `isoformat` writes it.
`chat_replies.json`
    For each of `CHAT_ROWS`, its `SESSIONS`, text only: conversations of user turns, each
    answered by `transformers` (CPU, bfloat16, as bunsen checks the row) greedily through its
    own KV cache from the chat-templated prompt (generation prompt on), until a stop token
    or `budget` tokens (`lm_fixture.greedy_reply`). The stop tokens are the row's
    `generation_config.json`'s, as bunsen's presets probe them. Each reply: its `ids` (the
    stop token included), its `text` (without it), and each step's `margins`. The reply
    joins the conversation as an assistant turn of its text.
"""

import datetime
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, MllamaForConditionalGeneration

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lm_fixture import greedy_reply, record, row_dirs  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/generation-model-validation/testdata/mllama/mllama"
IMAGES = ROOT / "crates/dev/bunsen-test-images/testdata"

IMAGE = "banana.jpg"
QUESTION = "What is in this image? Answer in one sentence."
NEW_TOKENS = 24
ROWS = ["llama-3.2-11b-vision-instruct"]
CHAT_ROWS = ["llama-3.2-11b-vision-instruct"]
OUTPUTS = ["vision", "chat"]
NOW = datetime.datetime(2025, 3, 14, 9, 26, 53)

CONVERSATIONS = {
    "one-turn": [{"role": "user", "content": "What is the capital of France?"}],
    "multi-turn": [
        {"role": "user", "content": "Name a colour."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "  And another, please.  "},
    ],
    "reply": [
        {"role": "user", "content": "Name a colour."},
        {"role": "assistant", "content": "Blue."},
    ],
    "system": [
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ],
    "system-turns": [
        {"role": "system", "content": "  You are a terse assistant.\nAnswer briefly.  "},
        {"role": "user", "content": "Name a colour."},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "And another?"},
    ],
}

SESSIONS = {
    "llama-3.2-11b-vision-instruct": [
        {"name": "two_turns", "budget": 48,
         "turns": ["Name three colours of the rainbow.", "Which of them is warmest?"]},
    ],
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


def as_parts(messages: list[dict]) -> list[dict]:
    """`messages` as the row's template reads them: a user's or assistant's content a list of
    one text part, a system turn's a string."""
    return [m if m["role"] == "system"
            else {**m, "content": [{"type": "text", "text": m["content"]}]}
            for m in messages]


def render(tok, messages: list[dict], add: bool) -> str:
    """`messages` rendered by the row's template at `NOW`, their content as `as_parts` gives
    it."""
    return tok.apply_chat_template(as_parts(messages), add_generation_prompt=add,
                                   tokenize=False, strftime_now=NOW.strftime)


def write_chat(dirs: dict) -> None:
    chat = {}
    for row in CHAT_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        templates = []
        for name, messages in CONVERSATIONS.items():
            for add in [True, False]:
                text = render(tok, messages, add)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                templates.append({"name": name, "messages": messages,
                                  "add_generation_prompt": add, "text": text, "ids": ids})
        chat[row] = {"templates": templates, "now": NOW.isoformat()}
        print(row, len(templates), "renders")
    (OUT / "chat.json").write_text(json.dumps(chat, ensure_ascii=False) + "\n")


def stop_ids(hf_dir: pathlib.Path) -> list[int]:
    """The row's stop tokens: its `generation_config.json`'s end of text."""
    eos = json.loads((hf_dir / "generation_config.json").read_text())["eos_token_id"]
    return eos if isinstance(eos, list) else [eos]


def write_sessions(dirs: dict) -> None:
    replies = {}
    for row in CHAT_ROWS:
        hf_dir = pathlib.Path(dirs[row])
        tok = AutoTokenizer.from_pretrained(hf_dir)
        model = MllamaForConditionalGeneration.from_pretrained(
            hf_dir, dtype=torch.bfloat16, attn_implementation="eager").eval()
        stops = stop_ids(hf_dir)
        sessions = []
        for session in SESSIONS[row]:
            messages, turns = [], []
            for user in session["turns"]:
                messages.append({"role": "user", "content": user})
                text = render(tok, messages, True)
                prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
                reply = greedy_reply(model, tok, prompt_ids, stops, session["budget"])
                turns.append({"user": user, "prompt_ids": prompt_ids, **reply})
                messages.append({"role": "assistant", "content": reply["text"]})
                print(row, session["name"], repr(reply["text"][:60]), "| min margin",
                      min(reply["margins"]))
            sessions.append({**session, "replies": turns})
        replies[row] = sessions
        del model
    (OUT / "chat_replies.json").write_text(json.dumps(replies, ensure_ascii=False) + "\n")


def main() -> None:
    outputs = [a for a in sys.argv[1:] if "=" not in a] or OUTPUTS
    unknown = set(outputs) - set(OUTPUTS)
    assert not unknown, f"not an output: {sorted(unknown)}"
    dirs = row_dirs([a for a in sys.argv[1:] if "=" in a], ROWS + CHAT_ROWS)
    if "vision" in outputs and all(row in dirs for row in ROWS):
        write_vision(dirs)
    if "chat" in outputs and all(row in dirs for row in CHAT_ROWS):
        write_chat(dirs)
        write_sessions(dirs)


if __name__ == "__main__":
    main()
