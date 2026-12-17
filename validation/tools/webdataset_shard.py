"""Reading samples from a webdataset shard, for the image classifier fixture generators.

The classifier generators (`gen_timm_fixtures.py`, and `agpl/gen_ultralytics_cls_fixtures.py`)
run their references on the first samples of ImageNet's validation shard, read here:

    from webdataset_shard import first_samples

    samples = first_samples(plan["shard"], plan["images"])

The AGPL generators may import this module; it imports nothing of theirs. Run the generators
with `python -I` from the repository root; each puts `tools/` on the path itself.
"""

import tarfile


def first_samples(shard: str, n: int) -> list:
    """The first `n` samples of a webdataset shard: `(key, jpeg bytes, class)`, in tar order."""
    samples: dict = {}
    order: list = []
    with tarfile.open(shard) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, field = member.name.rpartition("/")[2].partition(".")
            if field not in ("jpg", "cls"):
                continue
            if key not in samples:
                if len(order) == n:
                    break
                order.append(key)
                samples[key] = {}
            samples[key][field] = tar.extractfile(member).read()
    return [(k, samples[k]["jpg"], int(samples[k]["cls"].decode().strip())) for k in order]
