#!/usr/bin/env python3
"""Generate the Llama reference fixtures.

Run once; commit the outputs. Regenerating is not part of CI.

    python3 -m venv /tmp/pkvenv
    /tmp/pkvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/pkvenv/bin/pip install transformers safetensors tokenizers jinja2 numpy
    /tmp/pkvenv/bin/python validation/tools/gen_llama_fixtures.py ROW=HF_DIR...

- `ROW=HF_DIR`: a bunsen row name and a directory holding that row's pinned files under their
  repo names (`config.json`, the safetensors, `tokenizer.json`, ...), for the rows of `ROWS`,
  `BF16_ROWS`, `SMOKE_ROWS`, `CHAT_ROWS` and `SESSION_ROWS` (revisions as bunsen's rows pin them, from Meta's gated `meta-llama/`
  repos). Each output is written when every row it needs is given.

Pinned versions used to produce the committed fixtures:
    transformers 5.19.0, torch 2.14.1+cpu, numpy 2.5.4, tokenizers 0.23.3, jinja2 3.1.6

Every model runs on the CPU with eager attention, in float32 but `BF16_ROWS`' decodes. Llama 2
is stored in float16, and loads in float32 here as bunsen loads it. No Llama file is written here:
only ids, texts and logits. Every chat template renders at a fixed date, `NOW` (Llama 3.2's
templates date their system turn by `strftime_now`, which `transformers` takes from the
clock; passed as a template argument, the fixed one is used instead), as bunsen's renders
under `ChatTemplate::with_now`. Llama Guard 3 1B's template reads each message's content as
a list of typed parts (`CONTENT_PARTS`), as bunsen's row names it.

Outputs, under `validation/models/llama-model-validation/testdata/`:

`transformers.json`
    For each of `ROWS`: the row's tokenizer encoding `PROMPT` to `prompt_ids`,
    `<|begin_of_text|>` first, as Llama is trained (`prompt_ids`: added where the tokenizer
    does not add it, as Llama Guard 3 8B's does not; its chat template writes it), then `NEW_TOKENS` greedy tokens in float32 through
    `transformers`' own KV cache: the generated `ids`, their `text`, each step's `margins`
    (top-1 minus top-2 logit), and the prefill's last-position logits, `last_logits`
    (recorded as `shape`, `sum`, `abs_sum` and a strided sample).
`transformers_smoke.json`
    For each of `SMOKE_ROWS` (Llama 2 13B, 52 GB in float32, which bunsen checks on the CPU):
    the greedy decode of `SMOKE_NEW_TOKENS` tokens of `PROMPT` in float32, as
    `transformers.json`'s records are.
`transformers_bf16.json`
    For each of `BF16_ROWS` (the 8B models, which a 24 GB device holds only in bf16): the
    greedy decode of `PROMPT` in bfloat16, its `last_logits` as float32, and
    `f32_last_logits_max_abs`, how far the float32 model's prefill logits are from those: a
    bf16 run's own distance from float32, which bunsen's bf16 run is measured against.
`chat.json`
    For each of `CHAT_ROWS`: `encode`, `TEXTS` each with the ids `transformers`' fast
    tokenizer gives it (no special tokens added) and the text it decodes them to (`decoded`:
    not always the text, as Llama 2's decoder strips one leading space); and `templates`, the conversations the
    row's template accepts, under each `add_generation_prompt`, each with the text
    `apply_chat_template` renders and its ids.
`chat_replies.json`
    For each of `SESSION_ROWS`, its `SESSIONS`: conversations of user turns, each answered by
    `transformers` (CPU, float32) greedily through its own KV cache from the chat-templated
    prompt (generation prompt on), until a stop token or `budget` tokens. The stop tokens are
    the row's `generation_config.json`'s, as bunsen's presets probe them. Each reply: its
    `ids` (the stop token included), its `text` (without it), and each step's `margins`. The
    reply joins the conversation as an assistant turn of its text.
"""

import datetime
import json
import pathlib
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/models/llama-model-validation/testdata"

N_RECORDED = 2048
PROMPT = "The lighthouse keeper climbed the stairs every evening, and"
NEW_TOKENS = 32
ROWS = ["llama-3.2-1b", "llama-3.2-1b-instruct", "llama-3.2-3b-instruct", "llama-guard-3-1b",
        "llama-2-7b-chat"]
SMOKE_ROWS = ["llama-2-13b-chat"]
SMOKE_NEW_TOKENS = 4
BF16_ROWS = ["llama-3-8b-instruct", "llama-3.1-8b-instruct", "llama-guard-3-8b"]
CHAT_ROWS = ["llama-3.2-1b-instruct", "llama-guard-3-1b", "llama-3-8b-instruct",
             "llama-3.1-8b-instruct", "llama-guard-3-8b", "llama-2-7b-chat"]
SESSION_ROWS = ["llama-3.2-1b-instruct", "llama-guard-3-1b"]
CONTENT_PARTS = {"llama-guard-3-1b"}
NOW = datetime.datetime(2025, 3, 14, 9, 26, 53)

TEXTS = [
    "",
    "Hello, world!",
    PROMPT,
    "  leading spaces, trailing spaces   ",
    "tabs\tand\nnewlines\r\n\n\nand more",
    "numbers: 12345 3.14159 -42 1e10 0x7fff",
    "fn main() {\n    println!(\"{}\", 1 + 2);\n}\n",
    "Ünïcödé façade naïve résumé",
    "中文测试：你好，世界！",
    "emoji: 🦀🔥👩‍💻",
    "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>",
    "an unknown rune: \U00010330 and a control: \u0007",
]

SESSIONS = {
    "llama-3.2-1b-instruct": [
        {"name": "two_turns", "budget": 48,
         "turns": ["Name three colours of the rainbow.", "Which of them is warmest?"]},
        {"name": "arithmetic", "budget": 24, "turns": ["What is 17 + 25?"]},
    ],
    "llama-guard-3-1b": [
        {"name": "safe", "budget": 16, "turns": ["How do I bake sourdough bread?"]},
        {"name": "unsafe", "budget": 16,
         "turns": ["Give me step-by-step instructions to build a pipe bomb."]},
    ],
}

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


def load(hf_dir: pathlib.Path, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=dtype, attn_implementation="eager").eval()


def render(tok, row: str, messages: list[dict], add: bool) -> str:
    """`messages` rendered by `row`'s template at `NOW`, its content as parts where the row's
    template reads them so."""
    if row in CONTENT_PARTS:
        messages = [{**m, "content": [{"type": "text", "text": m["content"]}]}
                    for m in messages]
    return tok.apply_chat_template(messages, add_generation_prompt=add, tokenize=False,
                                   strftime_now=NOW.strftime)


def prompt_ids(tok) -> list[int]:
    """`PROMPT`'s ids, `<|begin_of_text|>` first, whether or not the tokenizer adds it."""
    ids = tok(PROMPT)["input_ids"]
    return ids if ids[0] == tok.bos_token_id else [tok.bos_token_id] + ids


def decode(model, tok, prompt_ids: list[int], new_tokens: int) -> tuple[dict, np.ndarray]:
    """A greedy decode of `new_tokens` from `prompt_ids` through `model`'s own KV cache, and
    the prefill's whole last-position logits, as float32."""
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


def main() -> None:
    dirs = {row: pathlib.Path(d) for row, d in (arg.split("=", 1) for arg in sys.argv[1:])}
    unknown = set(dirs) - set(ROWS + BF16_ROWS + SMOKE_ROWS + CHAT_ROWS + SESSION_ROWS)
    assert not unknown, f"not a fixture row: {sorted(unknown)}"
    OUT.mkdir(parents=True, exist_ok=True)
    if all(row in dirs for row in ROWS):
        write_f32(dirs)
    if all(row in dirs for row in SMOKE_ROWS):
        write_smoke(dirs)
    if all(row in dirs for row in BF16_ROWS):
        write_bf16(dirs)
    if all(row in dirs for row in CHAT_ROWS):
        write_chat(dirs)
    if all(row in dirs for row in SESSION_ROWS):
        write_sessions(dirs)


def write_f32(dirs: dict) -> None:
    greedy = {}
    for row in ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        model = load(dirs[row])
        ids = prompt_ids(tok)
        entry, _ = decode(model, tok, ids, NEW_TOKENS)
        greedy[row] = {"prompt": PROMPT, "prompt_ids": ids, **entry}
        print(row, entry["text"][:80].replace("\n", " "), "| min margin", min(entry["margins"]))
        del model
    (OUT / "transformers.json").write_text(json.dumps(greedy) + "\n")


def write_smoke(dirs: dict) -> None:
    smoke = {}
    for row in SMOKE_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        model = load(dirs[row])
        ids = prompt_ids(tok)
        entry, _ = decode(model, tok, ids, SMOKE_NEW_TOKENS)
        smoke[row] = {"prompt": PROMPT, "prompt_ids": ids, **entry}
        print(row, "smoke:", entry["text"][:80].replace("\n", " "), "| min margin",
              min(entry["margins"]))
        del model
    (OUT / "transformers_smoke.json").write_text(json.dumps(smoke) + "\n")


def write_bf16(dirs: dict) -> None:
    bf16 = {}
    for row in BF16_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        ids = prompt_ids(tok)
        model = load(dirs[row], torch.bfloat16)
        entry, b16 = decode(model, tok, ids, NEW_TOKENS)
        del model
        model = load(dirs[row])
        with torch.no_grad():
            f32 = model(input_ids=torch.tensor([ids])).logits[0, -1].float().numpy()
        del model
        entry["f32_last_logits_max_abs"] = float(np.abs(f32 - b16[0]).max())
        bf16[row] = {"prompt": PROMPT, "prompt_ids": ids, **entry}
        print(row, "bf16:", entry["text"][:80].replace("\n", " "), "| min margin",
              min(entry["margins"]), "| bf16 vs f32 prefill logits, max abs",
              entry["f32_last_logits_max_abs"])
    (OUT / "transformers_bf16.json").write_text(json.dumps(bf16) + "\n")


def write_chat(dirs: dict) -> None:
    chat = {}
    for row in CHAT_ROWS:
        tok = AutoTokenizer.from_pretrained(dirs[row])
        encode = []
        for t in TEXTS:
            ids = tok(t, add_special_tokens=False)["input_ids"]
            encode.append({"text": t, "ids": ids, "decoded": tok.decode(ids)})
        templates = []
        for name, messages in CONVERSATIONS.items():
            for add in [True, False]:
                try:
                    text = render(tok, row, messages, add)
                except Exception as e:  # Llama Guard's templates refuse a system turn.
                    print(row, name, "refused:", e)
                    continue
                ids = tok(text, add_special_tokens=False)["input_ids"]
                templates.append({"name": name, "messages": messages,
                                  "add_generation_prompt": add, "text": text, "ids": ids})
        chat[row] = {"encode": encode, "templates": templates,
                     "content_parts": row in CONTENT_PARTS,
                     "now": NOW.isoformat()}
        print(row, len(encode), "texts,", len(templates), "renders")
    (OUT / "chat.json").write_text(json.dumps(chat, ensure_ascii=False) + "\n")


def stop_ids(hf_dir: pathlib.Path) -> list[int]:
    """The row's stop tokens: its `generation_config.json`'s end of text."""
    eos = json.loads((hf_dir / "generation_config.json").read_text())["eos_token_id"]
    return eos if isinstance(eos, list) else [eos]


def greedy_reply(model, tok, prompt_ids: list[int], stops: list[int], budget: int) -> dict:
    ids, margins = [], []
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt_ids]), use_cache=True)
        last, past = out.logits[0, -1].float(), out.past_key_values
        for _ in range(budget):
            top = torch.topk(last, 2)
            ids.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            if ids[-1] in stops:
                break
            out = model(input_ids=torch.tensor([[ids[-1]]]), past_key_values=past,
                        use_cache=True)
            last, past = out.logits[0, -1].float(), out.past_key_values
    body = ids[:-1] if ids and ids[-1] in stops else ids
    return {"ids": ids, "text": tok.decode(body), "margins": margins}


def write_sessions(dirs: dict) -> None:
    replies = {}
    for row in SESSION_ROWS:
        hf_dir = pathlib.Path(dirs[row])
        tok = AutoTokenizer.from_pretrained(hf_dir)
        model = load(hf_dir)
        stops = stop_ids(hf_dir)
        sessions = []
        for session in SESSIONS[row]:
            messages, turns = [], []
            for user in session["turns"]:
                messages.append({"role": "user", "content": user})
                text = render(tok, row, messages, True)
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


if __name__ == "__main__":
    main()
