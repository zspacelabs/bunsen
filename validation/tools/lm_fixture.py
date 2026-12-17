"""The shared steps of the language-model reference fixture generators.

The LM generators (`gen_{qwen3,qwen3_5,llama,gemma,olmicro,olmoe,mllama}_fixtures.py`) run
`transformers` on the CPU over a row's pinned files and write JSON fixtures: a greedy decode
through the model's own cache, each step's top-2 margin, and records of the tensors the
validation crates compare against.

    from lm_fixture import NEW_TOKENS, PROMPT, decode

    prompt_ids = tok(PROMPT)["input_ids"]
    entry, last_logits = decode(model, tok, prompt_ids, NEW_TOKENS)
    greedy[row] = {"prompt": PROMPT, "prompt_ids": prompt_ids, **entry}

`record` is the writer of what `bunsen::support::testing::TensorRecord` reads; a change to
its keys is a change to that reader.

Run the generators with `python -I` from the repository root; each puts `tools/` on the
path itself.
"""

import pathlib
import random
from typing import Callable, Iterable

import numpy as np
import torch

N_RECORDED = 2048
"""About how many evenly strided samples `record` keeps of a tensor."""

PROMPT = "The lighthouse keeper climbed the stairs every evening, and"
"""The text every LM row's greedy decode starts from."""

NEW_TOKENS = 32
"""How many tokens a row's greedy decode of `PROMPT` generates."""

CHUNKS_MIN_POSITIONS = 200
"""The fewest ids `chunks_prompt` gives."""

CHUNK = 64
"""The delta rule's chunk, which `chunks_prompt`'s length is not a multiple of."""


def record(x) -> dict:
    """A tensor's record: its `shape`, `sum`, `abs_sum` (both in float64), and every
    `stride`-th element of its flattened values, `samples`."""
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    stride = max(1, flat.size // N_RECORDED)
    return {
        "shape": list(np.shape(x)),
        "sum": float(flat.sum()),
        "abs_sum": float(np.abs(flat).sum()),
        "stride": stride,
        "samples": [float(v) for v in flat[::stride]],
    }


def row_dirs(args: list[str], rows: Iterable[str]) -> dict[str, pathlib.Path]:
    """The `ROW=HF_DIR` arguments as a map of row to directory, each row one of `rows`."""
    dirs = {row: pathlib.Path(d) for row, d in (arg.split("=", 1) for arg in args)}
    unknown = set(dirs) - set(rows)
    assert not unknown, f"not a fixture row: {sorted(unknown)}"
    return dirs


def decode(model, tok, prompt_ids: list[int], new_tokens: int) -> tuple[dict, np.ndarray]:
    """A greedy decode of `new_tokens` from `prompt_ids` through `model`'s own cache: the
    generated `ids`, their `text`, each step's `margins` (top-1 minus top-2 logit) and a
    record of the prefill's last-position logits, `last_logits`; and those logits whole, as
    float32."""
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
            out = model(input_ids=torch.tensor([[ids[-1]]]), past_key_values=past, use_cache=True)
            last, past = out.logits[0, -1].float(), out.past_key_values
    return {
        "ids": ids,
        "text": tok.decode(ids),
        "margins": margins,
        "last_logits": record(last_logits),
    }, last_logits


def prefill_logits(model, prompt_ids: list[int]) -> np.ndarray:
    """`model`'s logits at the last position of a prefill of `prompt_ids`, as float32."""
    with torch.no_grad():
        return model(input_ids=torch.tensor([prompt_ids])).logits[0, -1].float().numpy()


def greedy_reply(model, tok, prompt_ids: list[int], stops: list[int], budget: int) -> dict:
    """A chat reply: greedy tokens from `prompt_ids` through `model`'s own cache until one of
    `stops` or `budget` tokens. Its `ids` (the stop token included), its `text` (without it)
    and each step's `margins`."""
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
            out = model(input_ids=torch.tensor([[ids[-1]]]), past_key_values=past, use_cache=True)
            last, past = out.logits[0, -1].float(), out.past_key_values
    body = ids[:-1] if ids and ids[-1] in stops else ids
    return {"ids": ids, "text": tok.decode(body), "margins": margins}


def f32_bf16_decodes(
    row: str,
    load: Callable[[torch.dtype], torch.nn.Module],
    tok,
    prompt_ids: list[int],
    new_tokens: int,
) -> dict:
    """The greedy decode of `new_tokens` from `prompt_ids` in float32 (`f32`) and in
    bfloat16 (`bf16`), each model `load(dtype)`'s; how far the two prefills' logits are
    apart, `bf16_vs_f32_last_logits_max_abs`; and how many leading tokens the two decodes
    agree on, `bf16_f32_agree`."""
    entry = {"prompt_ids": prompt_ids}
    logits = {}
    for name, dtype in [("f32", torch.float32), ("bf16", torch.bfloat16)]:
        model = load(dtype)
        entry[name], logits[name] = decode(model, tok, prompt_ids, new_tokens)
        del model
        print(
            row,
            name,
            len(prompt_ids),
            "positions:",
            entry[name]["text"][:80].replace("\n", " "),
            "| min margin",
            min(entry[name]["margins"]),
        )
    entry["bf16_vs_f32_last_logits_max_abs"] = float(np.abs(logits["f32"] - logits["bf16"]).max())
    agree = 0
    for x, y in zip(entry["f32"]["ids"], entry["bf16"]["ids"]):
        if x != y:
            break
        agree += 1
    entry["bf16_f32_agree"] = agree
    print(
        row,
        "bf16 vs f32: prefill logits max abs",
        entry["bf16_vs_f32_last_logits_max_abs"],
        "| agree on",
        agree,
        "tokens",
    )
    return entry


def ledger_conversation(items: int, seed: int) -> list[dict]:
    """A conversation over a generated warehouse ledger of `items` lines (no third-party
    text), drawn from `seed`: the ledger, two questions answered from it, then a last
    question for the model, about lines far behind it."""
    rng = random.Random(seed)
    materials = [
        "copper",
        "steel",
        "oak",
        "brass",
        "nylon",
        "cedar",
        "glass",
        "rubber",
        "cotton",
        "granite",
        "aluminium",
        "linen",
    ]
    goods = [
        "wire",
        "bolts",
        "planks",
        "hinges",
        "rope",
        "beams",
        "panes",
        "gaskets",
        "thread",
        "tiles",
        "brackets",
        "canvas",
        "nails",
        "pipes",
        "springs",
        "valves",
    ]
    ledger = []
    for i in range(1, items + 1):
        ledger.append(
            {
                "item": i,
                "what": f"{rng.choice(materials)} {rng.choice(goods)}",
                "units": rng.randint(3, 480),
                "price": rng.randint(25, 9999) / 100,
                "aisle": rng.choice("ABCDEFGH"),
                "shelf": rng.randint(1, 6),
            }
        )
    lines = [
        f"Item {e['item']:03d}: {e['what']}, {e['units']} units at {e['price']:.2f} each, "
        f"aisle {e['aisle']}, shelf {e['shelf']}."
        for e in ledger
    ]
    a, b = ledger[items // 5], ledger[items // 2]
    last = ledger[3]
    return [
        {
            "role": "user",
            "content": "Here is the warehouse ledger. Read it carefully: I will "
            "ask about it.\n\n" + "\n".join(lines),
        },
        {
            "role": "assistant",
            "content": f"I have read the ledger of {items} items, and I am "
            "ready for your questions.",
        },
        {"role": "user", "content": f"Where is item {a['item']:03d} kept?"},
        {
            "role": "assistant",
            "content": f"Item {a['item']:03d}, the {a['what']}, is kept in "
            f"aisle {a['aisle']}, shelf {a['shelf']}.",
        },
        {
            "role": "user",
            "content": f"How many units of item {b['item']:03d} are there, and at what price?",
        },
        {
            "role": "assistant",
            "content": f"There are {b['units']} units of item "
            f"{b['item']:03d}, the {b['what']}, at "
            f"{b['price']:.2f} each.",
        },
        {
            "role": "user",
            "content": f"What is item {last['item']:03d}, and where is it kept? "
            "Then list every other item kept in the same aisle.",
        },
    ]


def ledger_text(items: int, seed: int) -> str:
    """A generated harbour warehouse ledger of `items` lines, drawn from `seed`: no
    third-party text."""
    rng = random.Random(seed)
    goods = ["bolts", "hinges", "lanterns", "ropes", "barrels", "anchors", "sails", "nets"]
    lines = ["Harbour warehouse ledger, inventory by aisle:"]
    for i in range(items):
        lines.append(
            f"Aisle {i + 1}: {rng.randint(2, 90)} {rng.choice(goods)}, "
            f"checked by clerk {rng.randint(1, 9)}."
        )
    return "\n".join(lines)


def chunks_prompt(tok, seed: int) -> list[int]:
    """The ids of the shortest `ledger_text` (drawn from `seed`) of at least
    `CHUNKS_MIN_POSITIONS` ids whose length is not a multiple of the delta rule's `CHUNK`:
    a prefill whose linear layers carry their state across several chunks."""
    items = 8
    while True:
        ids = tok(ledger_text(items, seed))["input_ids"]
        if len(ids) >= CHUNKS_MIN_POSITIONS and len(ids) % CHUNK:
            return ids
        items += 1
