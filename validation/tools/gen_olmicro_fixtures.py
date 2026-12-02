#!/usr/bin/env python3
"""Generate the Olmicro reference fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors tokenizers numpy
    HF_HOME=/path/to/a/big/disk /tmp/pkvenv/bin/python -I validation/tools/gen_olmicro_fixtures.py

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, torch 2.14.1+cpu, numpy 2.5.4, tokenizers 0.23.3

The rows are fetched from the Hub at the commits bunsen's catalog pins them to (`COMMITS`):
each `allenai/olmicro-*-base` row at its `main` commit, and each training checkpoint, a row's
revision, at its branch's commit. `transformers` has no Olmicro of its own: every model is the
checkpoint's own remote code (`OlmicroForCausalLM`, `trust_remote_code`), at the same commit,
on the CPU with eager attention. The delta rule runs in its torch forms (`fla` is not
installed): the chunked one for a prefill, the recurrent one for each cached step. No Olmicro
file is written here: only ids, texts and logits.

Outputs, under `validation/models/olmicro-model-validation/testdata/`:

`transformers.json`
    For each of `ROWS`: the row's tokenizer encoding `PROMPT` (no special tokens: the
    tokenizer adds none) to `prompt_ids`, then `NEW_TOKENS` greedy tokens in float32 through
    `transformers`' own cache: the generated `ids`, their `text`, each step's `margins`
    (top-1 minus top-2 logit), and the prefill's last-position logits, `last_logits`
    (recorded as `shape`, `sum`, `abs_sum` and a strided sample).
`transformers_chunks.json`
    For each of `ROWS`: a prompt of at least `CHUNKS_MIN_POSITIONS` ids, not a multiple of the
    delta rule's chunk of 64 (a generated ledger, no third-party text), then
    `CHUNKS_NEW_TOKENS` greedy tokens in float32, recorded as above: a prefill whose linear
    layers carry their state across several chunks.
`transformers_bf16.json`
    For each of `ROWS`: the greedy decode of `PROMPT` in bfloat16, the checkpoints' stored
    dtype, its `last_logits` as float32, and `f32_last_logits_max_abs`, how far the float32
    model's prefill logits are from those: a bf16 run's own distance from float32, which
    bunsen's bf16 run is measured against.
`tokenizer.json`
    `TEXTS`, and the ids the 275M row's tokenizer encodes each to (no special tokens added;
    the five rows' `tokenizer.json` are one file), checked against the `tokenizers` library's
    own encoding of the same `tokenizer.json`.
"""

import json
import pathlib
import random

import numpy as np
import torch
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/olmicro-model-validation/testdata"

COMMITS = {
    "olmicro-275m-base": "04437a6ce781aa9fbd3063f74d372cf7e1999c06",
    "olmicro-450m-base": "24b0186980af347b9bad0ffc5b43363fef50892b",
    "olmicro-810m-base": "20b0f7e2f60945e1c301a59587f093e934395854",
    "olmicro-1.4b-base": "fa0993b51e6b1d0152332f4988edb7ddf9c66aeb",
    "olmicro-2.7b-base": "7a7826f1f95306b8e8f11da69a4ae6905dceab89",
    "olmicro-275m-base@stage1-step0161186": "3d565f20402b1ad7cae8d4dc046161666e15926b",
    "olmicro-275m-base@stage2-step0038147": "e6ba9d20149561ef7c49d20aeca3570421109fd0",
    "olmicro-450m-base@stage1-step0179814": "9729093dc7b240962e64a69a02ffb4af074d223c",
    "olmicro-450m-base@stage2-step0038147": "345d0ff6f349bec679ab1793a282d2c178951eb9",
    "olmicro-810m-base@stage1-step0269926": "ea3106e74d6b70f99941818599d0dbbbe9b1b0f5",
    "olmicro-810m-base@stage2-step0023842": "5d7b9f2d7b431b1a44b6c9d779e9b5c147359737",
    "olmicro-1.4b-base@stage1-step0308433": "c24d87825e4615abf3811a906a5dd1f8d4493d1a",
    "olmicro-1.4b-base@stage2-step0011921": "dc788ee330542d740133b138c0fb384d234794cf",
    "olmicro-2.7b-base@stage1-step0604266": "bd6cbc0f26643effe727dd652844ffc8d1d79b0a",
    "olmicro-2.7b-base@stage2-step0011921": "1f1aaa52c5ec00ec8b8ec4a3490bda267d4ca30a",
}
"""Each row's commit: a row's `main` (`$hub.$revision`), a revision's branch (`$at`)."""

ROWS = list(COMMITS)

N_RECORDED = 2048
PROMPT = "The lighthouse keeper climbed the stairs every evening, and"
NEW_TOKENS = 32
CHUNKS_MIN_POSITIONS = 200
CHUNKS_NEW_TOKENS = 16
CHUNKS_SEED = 20261202
CHUNK = 64

TEXTS = [
    PROMPT,
    "In 2024, the 12345 apples cost $3.50 each -- or 1,234.5678 in total.",
    "Don't split contractions: they'll, we've, I'm, it's.",
    "Whitespace  runs,\ttabs,\n\nand  trailing spaces   \n  then text.",
    "Unicode: café, naïve, Straße, 東京, Привет, 🚀 and ∑∫√.",
    "def f(x):\n    return x ** 2  # a comment\n",
    "The end of a document<|endoftext|>and the next one.",
]


def repo(row: str) -> str:
    return "allenai/" + row.split("@")[0]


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


def load(row: str, dtype):
    return AutoModelForCausalLM.from_pretrained(
        repo(row), revision=COMMITS[row], dtype=dtype, attn_implementation="eager",
        trust_remote_code=True,
    ).eval()


def tokenizer(row: str):
    return AutoTokenizer.from_pretrained(repo(row), revision=COMMITS[row])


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


def ledger_text(items: int) -> str:
    """A generated warehouse ledger, one line per item: no third-party text."""
    rng = random.Random(CHUNKS_SEED)
    goods = ["bolts", "hinges", "lanterns", "ropes", "barrels", "anchors", "sails", "nets"]
    lines = ["Harbour warehouse ledger, inventory by aisle:"]
    for i in range(items):
        lines.append(f"Aisle {i + 1}: {rng.randint(2, 90)} {rng.choice(goods)}, "
                     f"checked by clerk {rng.randint(1, 9)}.")
    return "\n".join(lines)


def chunks_prompt(tok) -> list[int]:
    """A ledger of at least `CHUNKS_MIN_POSITIONS` ids, cut so its length is not a multiple
    of the delta rule's chunk."""
    items = 8
    while True:
        ids = tok(ledger_text(items))["input_ids"]
        if len(ids) >= CHUNKS_MIN_POSITIONS and len(ids) % CHUNK:
            return ids
        items += 1


def write_tokenizer() -> None:
    row = ROWS[0]
    tok = tokenizer(row)
    raw = Tokenizer.from_file(hf_hub_download(repo(row), "tokenizer.json", revision=COMMITS[row]))
    cases = []
    for text in TEXTS:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert ids == raw.encode(text, add_special_tokens=False).ids, text
        cases.append({"text": text, "ids": ids})
    (OUT / "tokenizer.json").write_text(json.dumps({"row": row, "encode": cases}) + "\n")
    print("tokenizer:", [len(c["ids"]) for c in cases], flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_tokenizer()
    greedy, chunks, bf16 = {}, {}, {}
    for row in ROWS:
        tok = tokenizer(row)
        prompt_ids = tok(PROMPT)["input_ids"]
        chunk_ids = chunks_prompt(tok)

        model = load(row, torch.float32)
        entry, _ = decode(model, tok, prompt_ids, NEW_TOKENS)
        greedy[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, **entry}
        print(row, entry["text"][:80].replace("\n", " "), "| min margin", min(entry["margins"]),
              flush=True)
        with torch.no_grad():
            f32 = model(input_ids=torch.tensor([prompt_ids])).logits[0, -1].float().numpy()
        entry, _ = decode(model, tok, chunk_ids, CHUNKS_NEW_TOKENS)
        chunks[row] = {"prompt_ids": chunk_ids, **entry}
        print(row, f"{len(chunk_ids)} positions:", entry["text"][:80].replace("\n", " "),
              "| min margin", min(entry["margins"]), flush=True)
        del model

        model = load(row, torch.bfloat16)
        entry, b16 = decode(model, tok, prompt_ids, NEW_TOKENS)
        del model
        entry["f32_last_logits_max_abs"] = float(np.abs(f32 - b16[0]).max())
        bf16[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, **entry}
        print(row, "bf16:", entry["text"][:80].replace("\n", " "),
              "| bf16 vs f32 prefill logits, max abs", entry["f32_last_logits_max_abs"],
              flush=True)

    (OUT / "transformers.json").write_text(json.dumps(greedy) + "\n")
    (OUT / "transformers_chunks.json").write_text(json.dumps(chunks) + "\n")
    (OUT / "transformers_bf16.json").write_text(json.dumps(bf16) + "\n")


if __name__ == "__main__":
    main()
