# SPDX-License-Identifier: Apache-2.0
"""Frame-v5 group visibility for causal Realization attention.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/masks.py.
"""


def visible(
    q: dict[str, object],
    k: dict[str, object],
    mode: str = "causal",
    refiner: bool = False,
) -> bool:
    if q["sample"] != k["sample"]:
        return False
    elif q["kind"] == "padding" or k["kind"] == "padding":
        return q["kind"] == k["kind"] == "padding"
    elif mode == "bidirectional":
        if q["kind"] == "clean" or k["kind"] == "clean":
            raise ValueError("Bidirectional input contains a clean answer copy")
        else:
            return True
    elif mode != "causal":
        raise ValueError(mode)
    elif refiner:
        return k["kind"] == "shared" or (
            q["kind"] == k["kind"] == "text" and q["block"] == k["block"]
        )
    elif q["kind"] in ("reference", "shared"):
        return k["kind"] == q["kind"]
    elif k["kind"] in ("reference", "shared"):
        return True
    elif k["kind"] == "text":
        return k["block"] == q["block"]
    elif k["kind"] == "noisy":
        return q["kind"] == "noisy" and k["block"] == q["block"]
    elif k["kind"] == "clean":
        return k["block"] < q["block"] or (
            q["kind"] == "clean" and k["block"] == q["block"]
        )
    else:
        return False
