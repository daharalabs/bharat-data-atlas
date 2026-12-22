"""E2: tokens per word and tokens per FLORES sentence relative to English, for every registry tokenizer.

``flores_source.json`` is written as soon as FLORES is verified. ``--check-reference`` then compares the results
with the lab's published rows, and writes neither CSV if any differs.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from bda.tokenizer import flores
from bda.tokenizer.fertility import fertility
from bda.tokenizer.registry import TOKENIZERS, load_counter

TOLERANCE = 5e-5  # the published values have four decimals
UNIT = "word"


def measure(texts: dict[str, list[str]]) -> list[dict]:
    """One row per tokenizer and language."""
    rows = []
    for name in TOKENIZERS:
        counter = load_counter(name)
        for code, sentences in texts.items():
            row = fertility(counter, sentences, UNIT)
            rows.append({"tokenizer": name, "revision": counter.revision, "lang": code,
                         "short": flores.LANGS[code], "unit": UNIT, **row, "tag": "measured"})
        print(f"measured {name} @ {counter.revision}", flush=True)
    return rows


def check_reference(rows: list[dict], reference: dict) -> list[tuple]:
    """(tokenizer, language, ours, published) for every published value we miss or did not measure."""
    ours = {(r["tokenizer"], r["short"]): r["fertility"] for r in rows}
    problems = []
    for name, values in reference.items():
        for short, published in values.items():
            value = ours.get((name, short))
            if value is None or abs(value - published) > TOLERANCE:
                problems.append((name, short, value, published))
    return problems


def parity_rows(rows: list[dict]) -> list[dict]:
    """Tokens per sentence, and the same relative to the tokenizer's English (the sentences are parallel)."""
    english = {r["tokenizer"]: r["tokens"] / r["docs"] for r in rows if r["short"] == "en"}
    sentences = {r["tokenizer"]: r["docs"] for r in rows if r["short"] == "en"}
    out = []
    for r in rows:
        if r["docs"] != sentences[r["tokenizer"]]:
            raise ValueError(f"{r['tokenizer']} {r['lang']}: {r['docs']} sentences counted, but "
                             f"{sentences[r['tokenizer']]} in English, so the two cannot be compared")
        per_sentence = r["tokens"] / r["docs"]
        out.append({"tokenizer": r["tokenizer"], "lang": r["lang"], "short": r["short"], "sentences": r["docs"],
                    "tokens": r["tokens"], "tokens_per_sentence": per_sentence,
                    "parity": per_sentence / english[r["tokenizer"]], "revision": r["revision"], "tag": "measured"})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    """Rows to CSV, ratios at six decimals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-reference", action="store_true", help="fail if a published row does not reproduce")
    parser.add_argument("--data", type=Path, default=Path("data/flores200"), help="where FLORES is kept")
    parser.add_argument("--exp", type=Path, default=Path("experiments/E2"), help="experiment folder")
    args = parser.parse_args(argv)

    files = flores.fetch_flores(args.data)
    source = {"url": flores.URL, "sha256": flores.SHA256, "files": files, "licence": "CC-BY-SA-4.0"}
    (args.exp / "flores_source.json").write_text(json.dumps(source, indent=2) + "\n")
    rows = measure(flores.load_flores(args.data, list(flores.LANGS)))

    if args.check_reference:
        reference = json.loads((args.exp / "reference.json").read_text())["values"]
        problems = check_reference(rows, reference)
        total = sum(len(v) for v in reference.values())
        if problems:
            for name, short, value, published in problems:
                print(f"MISS {name} {short}: ours {value}, published {published}", file=sys.stderr)
            print(f"reference check FAILED: {len(problems)} of {total} values differ", file=sys.stderr)
            return 1
        print(f"reference check passed: {total} of {total} values within {TOLERANCE}")

    write_csv(args.exp / "results/fertility.csv", rows)
    write_csv(args.exp / "results/parity.csv", parity_rows(rows))
    print(f"wrote {args.exp / 'results'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
