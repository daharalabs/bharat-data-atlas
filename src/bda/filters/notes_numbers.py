"""The numbers E5's NOTES quote that no other result file holds.

``python -m bda.filters.notes_numbers --slices data/E5/slices --e1 data/E1/samples
--out experiments/E5/results/notes_numbers.json``

- Why datatrove's Gopher alpha-word rule drops parliament documents: among the documents it fails first, the share of
  its (spaCy) tokens that are punctuation or symbols only, the share of those made of markdown characters, and how many
  documents would pass without them.
- The length of the Hinglish lines, in whitespace words.
- The joiners in E1's FineWeb-2 Malayalam sample, which is larger than E5's slice.

Counts only; no text is written. Needs the ``filters`` extra.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
import regex
from datatrove.utils.text import split_into_words

from bda.filters.datatrove_ref import datatrove_verdicts
from bda.filters.heuristics import THRESHOLDS
from bda.filters.zw import ZWJ, ZWNJ, ZWSP

MARKDOWN = "|*#-_>`~"
_MARKDOWN_TOKEN = regex.compile(f"[{regex.escape(MARKDOWN)}]+")
_PUNCTUATION_TOKEN = regex.compile(r"[\p{P}\p{S}]+")
_CHILLUS = "\u0d7a\u0d7b\u0d7c\u0d7d\u0d7e\u0d7f"  # the atomic code points


def _texts(path: Path) -> list[str]:
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def parliament_alpha_rule(texts: list[str]) -> dict:
    verdicts = datatrove_verdicts(texts, filters=("gopher_quality",))
    failing = [
        text for text, v in zip(texts, verdicts, strict=True)
        if "gopher_below_alpha_threshold" in v["gopher_quality"].failed
    ]  # fmt: skip
    total = punctuation = markdown = would_pass = 0
    for text in failing:
        tokens = split_into_words(text, "eng")
        punct = [token for token in tokens if _PUNCTUATION_TOKEN.fullmatch(token)]
        alpha = sum(any(map(str.isalpha, token)) for token in tokens)
        rest = len(tokens) - len(punct)
        would_pass += bool(rest) and alpha / rest >= THRESHOLDS["min_alpha_words"]
        total += len(tokens)
        punctuation += len(punct)
        markdown += sum(bool(_MARKDOWN_TOKEN.fullmatch(token)) for token in punct)
    return {
        "documents": len(texts),
        "failing_first": len(failing),
        "punctuation_token_share": round(punctuation / total, 4) if total else 0.0,
        "markdown_characters": MARKDOWN,
        "markdown_share_of_punctuation_tokens": round(markdown / punctuation, 4) if punctuation else 0.0,
        "would_pass_without_punctuation_tokens": would_pass,
    }


def hinglish_lengths(texts: list[str]) -> dict:
    words = [len(text.split()) for text in texts]
    return {
        "documents": len(texts),
        "median_words": median(words),
        "share_under_50_words": round(sum(n < THRESHOLDS["min_words"] for n in words) / len(words), 4),
        "mean_chars": round(sum(map(len, texts)) / len(texts), 1),
    }


def joiner_counts(path: Path) -> dict:
    texts = _texts(path)
    return {
        "sample": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "documents": len(texts),
        "chars": sum(map(len, texts)),
        "zwj": sum(text.count(ZWJ) for text in texts),
        "zwnj": sum(text.count(ZWNJ) for text in texts),
        "zwsp": sum(text.count(ZWSP) for text in texts),
        "atomic_chillus": sum(text.count(char) for text in texts for char in _CHILLUS),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E5: the numbers only the NOTES quote.")
    parser.add_argument("--slices", type=Path, required=True)
    parser.add_argument("--e1", type=Path, required=True, help="E1's samples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    record = {
        "tag": "measured",
        "parliament_alpha_rule": parliament_alpha_rule(_texts(args.slices / "en_parliament.parquet")),
        "hinglish": hinglish_lengths(_texts(args.slices / "hinglish.parquet")),
        "e1_malayalam_sample": joiner_counts(args.e1 / "fineweb-2.ml.parquet"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"notes numbers -> {args.out}")


if __name__ == "__main__":
    main()
