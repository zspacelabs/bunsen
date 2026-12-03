#!/usr/bin/env python3
"""Generate the OLMoE reference fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /media/Data/bunsen-tmp/pkvenv
    /media/Data/bunsen-tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /media/Data/bunsen-tmp/pkvenv/bin/pip install transformers safetensors tokenizers numpy
    /media/Data/bunsen-tmp/pkvenv/bin/python -I validation/tools/gen_olmoe_fixtures.py ROW=HF_DIR...

- `ROW=HF_DIR`: a bunsen row name and a directory holding that row's pinned files under their
  repo names (`config.json`, the safetensors shards and index, `tokenizer.json`, ...), each
  at the commit bunsen's catalog pins it to (`COMMITS`), for the rows of `F32_ROWS`,
  `BF16_ROWS` and `SLICE_ROWS`. Each output is written when every row it needs is given.

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, torch 2.14.1+cpu, numpy 2.5.5, tokenizers 0.23.3

Every model is `transformers`' own `OlmoeForCausalLM` on the CPU, with eager attention and
the experts' eager loop. No OLMoE file is written here: only ids, texts and logits.

Outputs, under `validation/models/olmoe-model-validation/testdata/`:

`transformers.json`
    For each of `F32_ROWS` (the 0125 base, f32 on disk): the row's tokenizer encoding
    `PROMPT` to `prompt_ids`, then `NEW_TOKENS` greedy tokens in float32 through
    `transformers`' own cache: the generated `ids`, their `text`, each step's `margins` (top-1
    minus top-2 logit), and the prefill's last-position logits, `last_logits` (recorded as
    `shape`, `sum`, `abs_sum` and a strided sample).
`transformers_bf16.json`
    For each of `BF16_ROWS`: the greedy decode of `PROMPT` in bfloat16, the checkpoints'
    stored dtype, its `last_logits` as float32, and `f32_last_logits_max_abs`, how far the
    float32 model's prefill logits are from those: a bf16 run's own distance from float32,
    which bunsen's bf16 run is measured against.
`transformers_slice.json`
    For each of `SLICE_ROWS` (the 0924 base, which no card holds whole in float32): the
    output of its first `SLICE_LAYERS` layers over `PROMPT`'s ids in float32, before the
    final norm (`hidden_states[SLICE_LAYERS]`). bunsen's slice of the same layers is held to
    it.
`chat.json`
    For each of `CHAT_ROWS`: each of `CONVERSATIONS` rendered by the row's chat template
    (its `tokenizer_config.json`'s), with and without the generation prompt, by
    `apply_chat_template`, and the ids its text encodes to (no special tokens added: the
    template writes them).
`tokenizer.json`
    `TEXTS`, and the ids each release's tokenizer (0924's and 0125's, which name two ids
    apart) encodes each to, no special tokens added, checked against the `tokenizers`
    library's own encoding of the same `tokenizer.json`.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer, OlmoeForCausalLM

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/olmoe-model-validation/testdata"

COMMITS = {
    "olmoe-1b-7b-0924": "6d84c48581ece794365f2b8e9cfb043c68ade9c5",
    "olmoe-1b-7b-0125": "9b0c1aa87e34a20052389dce1f0cf01da783f654",
    "olmoe-1b-7b-0125-instruct": "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    "olmoe-1b-7b-0924-instruct": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
}
"""Each row's `main` commit, as bunsen's catalog pins it (`$hub.$revision`)."""

F32_ROWS = ["olmoe-1b-7b-0125"]
BF16_ROWS = ["olmoe-1b-7b-0924", "olmoe-1b-7b-0125-instruct"]
SLICE_ROWS = ["olmoe-1b-7b-0924"]
SLICE_LAYERS = 12
TOKENIZER_ROWS = ["olmoe-1b-7b-0924", "olmoe-1b-7b-0125"]
CHAT_ROWS = ["olmoe-1b-7b-0924-instruct", "olmoe-1b-7b-0125-instruct"]
"""One row of each chat template: 0924's (its SFT's too) and 0125's (its DPO's too), Tulu's,
which differ in whitespace."""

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
}

N_RECORDED = 2048
PROMPT = "The lighthouse keeper climbed the stairs every evening, and"
NEW_TOKENS = 32

TEXTS = [
    PROMPT,
    "In 2024, the 12345 apples cost $3.50 each -- or 1,234.5678 in total.",
    "Don't split contractions: they'll, we've, I'm, it's.",
    "Whitespace  runs,\ttabs,\n\nand  trailing spaces   \n  then text.",
    "Unicode: café, naïve, Straße, 東京, Привет, 🚀 and ∑∫√.",
    "def f(x):\n    return x ** 2  # a comment\n",
    "The end of a document<|endoftext|>and the next one.",
    "Contact |||EMAIL_ADDRESS||| or |||PHONE_NUMBER||| from |||IP_ADDRESS|||.",
]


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


def load(path: pathlib.Path, dtype):
    model = OlmoeForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
    model.config._experts_implementation = "eager"
    return model.eval()


def decode(model, tok, prompt_ids: list[int], new_tokens: int) -> tuple[dict, np.ndarray]:
    """A greedy decode of `new_tokens` from `prompt_ids` through `model`'s own cache, and the
    prefill's whole last-position logits, as float32."""
    ids, margins = [], []
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt_ids]), use_cache=True)
        last = out.logits[0, -1].float()
        last_logits = last.numpy()[None]
        past = out.past_key_values
        for _ in range(new_tokens):
            top = torch.topk(last, 2)
            ids.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            out = model(input_ids=torch.tensor([[ids[-1]]]), past_key_values=past,
                        use_cache=True)
            last, past = out.logits[0, -1].float(), out.past_key_values
    return {"ids": ids, "text": tok.decode(ids), "margins": margins,
            "last_logits": record(last_logits)}, last_logits


def check_commit(row: str, path: pathlib.Path) -> None:
    """The directory's `config.json` is an OLMoE's; the row is a fixture row."""
    assert row in COMMITS, f"not a fixture row: {row}"
    config = json.loads((path / "config.json").read_text())
    assert config["model_type"] == "olmoe", (row, config["model_type"])


def write_f32(dirs: dict) -> None:
    greedy = {}
    for row in F32_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        prompt_ids = tok(PROMPT)["input_ids"]
        model = load(dirs[row], torch.float32)
        entry, _ = decode(model, tok, prompt_ids, NEW_TOKENS)
        del model
        greedy[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, **entry}
        print(row, entry["text"][:80].replace("\n", " "), "| min margin", min(entry["margins"]),
              flush=True)
    (OUT / "transformers.json").write_text(json.dumps(greedy) + "\n")


def write_bf16(dirs: dict) -> None:
    bf16 = {}
    for row in BF16_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        prompt_ids = tok(PROMPT)["input_ids"]
        model = load(dirs[row], torch.float32)
        with torch.no_grad():
            f32 = model(input_ids=torch.tensor([prompt_ids])).logits[0, -1].float().numpy()
        del model
        model = load(dirs[row], torch.bfloat16)
        entry, b16 = decode(model, tok, prompt_ids, NEW_TOKENS)
        del model
        entry["f32_last_logits_max_abs"] = float(np.abs(f32 - b16[0]).max())
        bf16[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, **entry}
        print(row, "bf16:", entry["text"][:80].replace("\n", " "),
              "| bf16 vs f32 prefill logits, max abs", entry["f32_last_logits_max_abs"],
              "| min margin", min(entry["margins"]), flush=True)
    (OUT / "transformers_bf16.json").write_text(json.dumps(bf16) + "\n")


def write_slice(dirs: dict) -> None:
    slices = {}
    for row in SLICE_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        prompt_ids = tok(PROMPT)["input_ids"]
        model = load(dirs[row], torch.float32)
        with torch.no_grad():
            out = model.model(input_ids=torch.tensor([prompt_ids]), output_hidden_states=True)
        del model
        hidden = out.hidden_states[SLICE_LAYERS].numpy()
        slices[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, "layers": SLICE_LAYERS,
                       "hidden": record(hidden)}
        print(row, f"first {SLICE_LAYERS} layers: hidden max abs", float(np.abs(hidden).max()),
              flush=True)
    (OUT / "transformers_slice.json").write_text(json.dumps(slices) + "\n")


def write_tokenizer(dirs: dict) -> None:
    out = {}
    for row in TOKENIZER_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        raw = Tokenizer.from_file(str(dirs[row] / "tokenizer.json"))
        cases = []
        for text in TEXTS:
            ids = tok(text, add_special_tokens=False)["input_ids"]
            assert ids == raw.encode(text, add_special_tokens=False).ids, (row, text)
            cases.append({"text": text, "ids": ids})
        out[row] = cases
        print("tokenizer", row, [len(c["ids"]) for c in cases], flush=True)
    (OUT / "tokenizer.json").write_text(json.dumps(out) + "\n")


def write_chat(dirs: dict) -> None:
    chat = {}
    for row in CHAT_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        templates = []
        for name, messages in CONVERSATIONS.items():
            for add in [True, False]:
                text = tok.apply_chat_template(messages, add_generation_prompt=add,
                                               tokenize=False)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                templates.append({"name": name, "messages": messages,
                                  "add_generation_prompt": add, "text": text, "ids": ids})
        chat[row] = {"templates": templates}
        print("chat", row, len(templates), "renders", flush=True)
    (OUT / "chat.json").write_text(json.dumps(chat, ensure_ascii=False) + "\n")


def main() -> None:
    dirs = {row: pathlib.Path(d) for row, d in (arg.split("=", 1) for arg in sys.argv[1:])}
    for row, path in dirs.items():
        check_commit(row, path)
    OUT.mkdir(parents=True, exist_ok=True)
    if all(row in dirs for row in TOKENIZER_ROWS):
        write_tokenizer(dirs)
    if all(row in dirs for row in CHAT_ROWS):
        write_chat(dirs)
    if all(row in dirs for row in SLICE_ROWS):
        write_slice(dirs)
    if all(row in dirs for row in F32_ROWS):
        write_f32(dirs)
    if all(row in dirs for row in BF16_ROWS):
        write_bf16(dirs)


if __name__ == "__main__":
    main()
