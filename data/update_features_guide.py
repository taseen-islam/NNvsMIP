"""Check that features.md documents exactly the features DataLoader outputs.

Run it after adding, renaming or removing a property in dataloader.py:

    python data/update_features_guide.py            # report problems, exit 1 if any
    python data/update_features_guide.py --stub     # also append TODO rows for undocumented features

It also works as a test: `pytest data/update_features_guide.py`.

Checks:
  * every name in DataLoader.ALL_PROPERTIES has a row in features.md
  * every feature row in features.md still exists in DataLoader.ALL_PROPERTIES
  * no feature has more than one row

Cross-sectional columns (<feature>_z, _rank, _sector_z) are documented once as
template rows (`<feature>_z` ...), and every base in DataLoader.CS_BASE must
itself have a row.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from dataloader import DataLoader  # noqa: E402

DEFAULT_DOC = HERE / "features.md"
KEY_COLUMNS = {"Date", "Ticker", "Interval", *DataLoader.INDEX_COLUMNS}  # not in ALL_PROPERTIES
CS_TEMPLATES = {f"<feature>{s}" for s in DataLoader.CS_SUFFIXES}
ROW_RE = re.compile(r"^\| `([^`]+)` \|", re.MULTILINE)
TODO_HEADER = "## Undocumented features (TODO)"
TODO_TABLE_HEAD = (
    "| Feature | Type | PIT? | What it is | Easily confused with |\n"
    "|---|---|---|---|---|\n"
)


def check(doc_path: Path = DEFAULT_DOC) -> dict[str, list[str]]:
    """Return {"missing": [...], "extra": [...], "duplicates": [...]} (all empty if OK)."""
    rows = ROW_RE.findall(doc_path.read_text())
    documented = [r for r in rows if r not in KEY_COLUMNS]
    actual = set(DataLoader.ALL_PROPERTIES) - set(DataLoader.CS_PROPERTIES) | CS_TEMPLATES
    return {
        "missing": sorted(actual - set(documented)),
        "extra": sorted(set(documented) - actual),
        "duplicates": sorted(n for n, c in Counter(documented).items() if c > 1),
    }


def add_stubs(missing: list[str], doc_path: Path = DEFAULT_DOC) -> None:
    """Append placeholder rows for undocumented features, to be filled in by hand."""
    stub_rows = [
        f"| `{name}` | Float64 | ? | TODO: describe. | TODO |" for name in missing
    ]
    lines = doc_path.read_text().splitlines()
    if TODO_HEADER in lines:  # extend the existing TODO table
        i = lines.index(TODO_HEADER) + 1
        while i < len(lines) and not lines[i].startswith("|"):
            i += 1
        while i < len(lines) and lines[i].startswith("|"):
            i += 1
        lines[i:i] = stub_rows
    else:
        lines += ["", "---", "", TODO_HEADER, "", *TODO_TABLE_HEAD.splitlines(), *stub_rows]
    doc_path.write_text("\n".join(lines) + "\n")


def test_features_guide_is_current() -> None:
    problems = {k: v for k, v in check().items() if v}
    assert not problems, f"features.md is out of date: {problems}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC, help="path to features.md")
    parser.add_argument(
        "--stub", action="store_true", help="append TODO rows for undocumented features"
    )
    args = parser.parse_args()

    result = check(args.doc)
    labels = {
        "missing": "Features with no row in the guide",
        "extra": "Rows in the guide that are not DataLoader features (renamed or removed?)",
        "duplicates": "Features documented more than once",
    }
    for key, names in result.items():
        if names:
            print(f"{labels[key]} ({len(names)}):")
            for n in names:
                print(f"  - {n}")

    if args.stub and result["missing"]:
        add_stubs(result["missing"], args.doc)
        print(f"\nAppended {len(result['missing'])} TODO row(s) to {args.doc.name}; fill them in.")

    if any(result.values()):
        return 1
    print(f"{args.doc.name} is up to date ({len(DataLoader.ALL_PROPERTIES)} columns).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
