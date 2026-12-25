"""E5's ZWJ/ZWNJ check: how much Indic text uses the joiners, and what stripping U+200B-U+200D would change.

``python -m bda.filters.zw --slices data/E5/slices --out experiments/E5/results/zw.csv``

``strip_zw`` stands in for the ``clean_text`` of the course's widget (W17; the audit's contradiction 5), which removes
the zero-width space, the non-joiner and the joiner. It is for this comparison only: our pipeline never applies it.

Counts are in code points. A word is ``bda.audit.text.words``' word (NFC, lower case, joiners included).
"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from bda.audit.text import words
from bda.filters.e5 import LANG_SCRIPT, source_filtering
from bda.filters.heuristics import ZWJ, ZWNJ, ZWSP
from bda.tokenizer.e4b import load_proxy_tokenizer

_STRIP = str.maketrans("", "", ZWSP + ZWNJ + ZWJ)
_BATCH = 256  # documents encoded at a time


def strip_zw(text: str) -> str:
    """``text`` without U+200B, U+200C and U+200D."""
    return text.translate(_STRIP)


def zw_report(texts: Iterable[str], tokenizer: Tokenizer) -> dict:
    """Joiner use in ``texts`` and the effect of ``strip_zw`` on them.

    Shares of documents holding a ZWNJ or ZWJ; each of the three characters per million characters; the share of word
    occurrences with a ZWNJ or ZWJ; the tokens of ``tokenizer`` before and after stripping (no special tokens); and
    ``words_merged_after_strip``, the distinct words that become the same as another distinct word once stripped (both
    words of such a pair count).
    """
    texts = list(texts)
    chars, documents, total = 0, Counter(), Counter()
    vocabulary, occurrences, joined = set(), 0, 0
    for text in texts:
        chars += len(text)
        for char in (ZWSP, ZWNJ, ZWJ):
            found = text.count(char)
            total[char] += found
            documents[char] += bool(found)
        found = words(text)
        vocabulary.update(found)
        occurrences += len(found)
        joined += sum(ZWNJ in word or ZWJ in word for word in found)

    def tokens(batch: list[str]) -> int:
        return sum(len(encoding.ids) for encoding in tokenizer.encode_batch(batch, add_special_tokens=False))

    before = after = 0
    for start in range(0, len(texts), _BATCH):
        batch = texts[start : start + _BATCH]
        before += tokens(batch)
        after += tokens([strip_zw(text) for text in batch])
    stripped = defaultdict(int)
    for word in vocabulary:
        stripped[strip_zw(word)] += 1

    def share(part, whole):
        return part / whole if whole else 0.0

    return {
        "docs": len(texts),
        "docs_with_zwnj_share": share(documents[ZWNJ], len(texts)),
        "docs_with_zwj_share": share(documents[ZWJ], len(texts)),
        "zwnj_per_mchar": share(total[ZWNJ] * 1e6, chars),
        "zwj_per_mchar": share(total[ZWJ] * 1e6, chars),
        "zwsp_per_mchar": share(total[ZWSP] * 1e6, chars),
        "words_with_joiner_share": share(joined, occurrences),
        "tokens_before": before,
        "tokens_after_strip": after,
        "words_merged_after_strip": sum(n for n in stripped.values() if n > 1),
    }


def zw_table(slices: Path, tokenizer: Tokenizer, sha256: str) -> pd.DataFrame:
    """``zw_report`` for the FineWeb-2 and the Pralekha slice of every Indic language that has one."""
    rows = []
    for lang in LANG_SCRIPT:
        for name in (f"indic_web.{lang}", f"pralekha.{lang}"):
            path = Path(slices) / f"{name}.parquet"
            if not path.exists():
                continue
            texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
            row = {"slice": name, "lang": lang, "source_filtering": source_filtering(name)}
            rows.append(row | zw_report(texts, tokenizer) | {"tokenizer_sha256": sha256, "tag": "measured"})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E5: the ZWJ/ZWNJ check.")
    parser.add_argument("--slices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    path, sha256 = load_proxy_tokenizer()
    table = zw_table(args.slices, Tokenizer.from_file(str(path)), sha256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    print(f"ZW check: {len(table)} slices -> {args.out}")


if __name__ == "__main__":
    main()
