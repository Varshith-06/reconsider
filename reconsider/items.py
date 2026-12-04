"""Build and validate benchmark items (§3)."""
from __future__ import annotations

import random
import sys
from typing import Any

from .families import get_family
from .schema import Item


def make_items(family: str, n: int, seed: int = 0, heldout_every: int = 5, validate: bool = True,
               **params: Any) -> list[Item]:
    """Generate n valid items. Every `heldout_every`-th item goes to the held-out split (20%), kept for testing fixes."""
    fam = get_family(family)
    rng = random.Random(seed)
    items: list[Item] = []
    i = 0
    rejected = 0
    while len(items) < n:
        it = fam.generate(rng, i, **params)
        i += 1
        if validate:
            problems = fam.validate(it)
            if problems:
                rejected += 1
                print(f"rejected {it.item_id}: {problems}", file=sys.stderr)
                continue
        it.item_id = f"{it.item_id.split('-')[0]}-{len(items):04d}"
        it.split = "heldout" if heldout_every and len(items) % heldout_every == heldout_every - 1 else "main"
        items.append(it)
    if rejected:
        print(f"{rejected} items rejected by validation", file=sys.stderr)
    return items
