#!/usr/bin/env python3
"""README.md's tables are for people: every number cell is one plain figure, optionally bold and with a size label in
brackets ("**5,592** (32k, int8)"). Ranges, (min-max), +- and counts belong in docs/benchmarks.md. A projected row
(its setup says "projected") may give a range."""
import pathlib
import re
import unittest

README = pathlib.Path(__file__).resolve().parents[2] / "README.md"
FIGURE = re.compile(r"^(\*\*)?~?[0-9][0-9,]*(\.[0-9]+)?(\*\*)?( \([^()]*[a-z][^()]*\))?$")


def number_cells(text):
    """(line number, cell) for every cell of a table row that holds a digit, past the row's first two columns."""
    for n, line in enumerate(text.splitlines(), 1):
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or "projected" in line:
            continue
        for c in cells[2:]:
            if any(ch.isdigit() for ch in c):
                yield n, c


class ReadmeCells(unittest.TestCase):
    def test_one_figure_a_cell(self):
        bad = [f"README.md:{n}: {c!r}" for n, c in number_cells(README.read_text()) if not FIGURE.match(c)]
        self.assertEqual(bad, [], "a README number cell holds more than one plain figure:\n" + "\n".join(bad))

    def test_the_rule(self):
        ok = ["227", "**10,070** (4k)", "**5,592** (32k, int8)", "~6,400"]
        no = ["274 (218-346)", "115-199", "**115-199**", "208 +- 11", "292 (218-479)"]
        self.assertTrue(all(FIGURE.match(c) for c in ok))
        self.assertFalse(any(FIGURE.match(c) for c in no))


if __name__ == "__main__":
    unittest.main()
