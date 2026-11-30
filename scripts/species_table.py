#!/usr/bin/env python3
"""
species_table.py — write :data:`kg_utils.viz3d.species.SPECIES` as JSON.

The Knowledge Press web forest mirrors these habits by hand in
``web/src/game/species.ts``; its parity test reads this file's output,
committed as ``web/tests/fixtures/species_table.json``, and fails when the
two tables drift apart.

Usage::

    python scripts/species_table.py > ../knowledge_press/web/tests/fixtures/species_table.json

Author: Eric G. Suchanek, PhD
"""

from __future__ import annotations

import json
import sys

from kg_utils.viz3d.species import species_table


def main() -> None:
    json.dump(species_table(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
