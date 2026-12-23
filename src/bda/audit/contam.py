"""Benchmark contamination: n-gram overlap with evaluation-only test sets.

``python -m bda.audit.contam --out data/bench_index.pkl --cache data/bench``

Prose items are indexed as word 13-grams, code items as 20-grams of whitespace-separated tokens, both on NFC lower-case
text. The run lengths, 13 words for prose and 20 tokens for code, are the Team 9 decontamination rule of the ERA V5
course lab, re-implemented from the lab repo's ``teams/09-evaluation/decontam`` (its short-item and boilerplate rules
are not).

The index holds hashes and benchmark names, never benchmark text, and it is not committed. An item shorter than n
cannot be matched; the build records how many such items each benchmark has. A set that cannot be loaded is recorded as
not indexed, with the error type, in the index and in the record; ``--if-incomplete`` rebuilds until every set is in.
"""

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import pyarrow.parquet as pq

from bda.audit.text import normalise, words

KINDS = ("prose", "code")


def _hashes(tokens: list[str], n: int) -> Iterator[int]:
    for i in range(len(tokens) - n + 1):
        yield int.from_bytes(hashlib.blake2b("\x1f".join(tokens[i : i + n]).encode(), digest_size=8).digest())


class NgramIndex:
    def __init__(self, n: int = 13, code_n: int = 20):
        self.n, self.code_n = n, code_n
        self.names: list[str] = []
        self.grams: dict[str, dict[int, int]] = {kind: {} for kind in KINDS}  # hash -> bit mask of names
        self.not_indexed: dict[str, str] = {}  # benchmark name -> why it is missing

    def _tokens(self, text: str, kind: str) -> list[str]:
        return words(text) if kind == "prose" else normalise(text).split()

    def add(self, text: str, kind: str, name: str = "unnamed") -> bool:
        """Index one benchmark item. Return False if it is too short to have an n-gram."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if name not in self.names:
            self.names.append(name)
        bit = 1 << self.names.index(name)
        table = self.grams[kind]
        added = False
        for gram in _hashes(self._tokens(text, kind), self.n if kind == "prose" else self.code_n):
            table[gram] = table.get(gram, 0) | bit
            added = True
        return added

    def _masks(self, text: str) -> Iterator[int]:
        for kind, n in (("prose", self.n), ("code", self.code_n)):
            table = self.grams[kind]
            if table:
                for gram in _hashes(self._tokens(text, kind), n):
                    if gram in table:
                        yield table[gram]

    def hits(self, text: str) -> int:
        """The number of n-gram positions of ``text`` that are in the index."""
        return sum(1 for _ in self._masks(text))

    def matched(self, text: str) -> dict[str, int]:
        """Hits per benchmark name."""
        found = Counter()
        for mask in self._masks(text):
            found.update(name for i, name in enumerate(self.names) if mask >> i & 1)
        return dict(found)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            state = {"n": self.n, "code_n": self.code_n, "names": self.names, "grams": self.grams}
            pickle.dump({**state, "not_indexed": self.not_indexed}, file)

    @classmethod
    def load(cls, path: Path) -> "NgramIndex":
        """Read an index this module wrote. Pickle runs code, so never load one from elsewhere."""
        with Path(path).open("rb") as file:
            state = pickle.load(file)  # our own file under data/
        index = cls(state["n"], state["code_n"])
        index.names, index.grams = state["names"], state["grams"]
        index.not_indexed = state.get("not_indexed", {})
        return index


# Evaluation-only sets, at pinned commits. Each entry: name, repo, commit, files.
BELEBELE = ("hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu")
MILU_CONFIGS = (
    "Bengali", "English", "Gujarati", "Hindi", "Kannada", "Malayalam", "Marathi", "Odia", "Punjabi", "Tamil", "Telugu",
)
QUEST_FILES = (
    "Assamese", "Bengali", "English", "Gujarati", "Hindi", "Kannada", "Malayalam", "Marathi", "Odia", "Punjabi",
    "Tamil", "Telugu", "Urdu",
)
BENCHMARKS = {
    "MILU-1.5 test": (
        "ai4bharat/MILU-1.5", "d8a3cc2b4223989399adef5c2685915099e371a5",
        [f"{c}/test-00000-of-00001.parquet" for c in MILU_CONFIGS],
    ),
    "Belebele hi/bn/ta/te": (
        "facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b", [f"data/{c}.jsonl" for c in BELEBELE],
    ),
    "IndicQuest-v2": (
        "l3cube-pune/IndicQuest-v2", "bcaa9fbb1c1f531b0021554680dec36511f2cc07", [f"{f}.csv" for f in QUEST_FILES],
    ),
    "GSM8K test": (
        "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-00000-of-00001.parquet"],
    ),
    "HumanEval": (
        "openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        ["openai_humaneval/test-00000-of-00001.parquet"],
    ),
    "MBPP": (
        "google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        [f"full/{s}-00000-of-00001.parquet" for s in ("prompt", "test", "train", "validation")],
    ),
}


FLORES = "FLORES-200 devtest"


def missing_sets(index: NgramIndex) -> list[str]:
    """The benchmarks that are not, or not wholly, in ``index``."""
    return [name for name in (*BENCHMARKS, FLORES) if name not in index.names or name in index.not_indexed]


def _rows(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8-sig", newline="") as file:
        if path.suffix == ".csv":
            return list(csv.DictReader(file))
        return [json.loads(line) for line in file if line.strip()]


def item_texts(name: str, row: dict) -> list[tuple[str, str]]:
    """The (text, kind) pairs to index for one benchmark row."""
    if name.startswith("MILU"):
        options = [str(row[f"option{i}"]) for i in range(1, 5)]
        return [(f"{row['question']} {' '.join(options)}", "prose")]
    if name.startswith("Belebele"):
        options = [str(row[f"mc_answer{i}"]) for i in range(1, 5)]
        return [(row["flores_passage"], "prose"), (f"{row['question']} {' '.join(options)}", "prose")]
    if name.startswith("IndicQuest"):
        return [(str(value), "prose") for key, value in row.items() if value and key.lower() in ("question", "answer")]
    if name.startswith("GSM8K"):
        return [(row["question"], "prose"), (row["answer"], "prose")]
    if name == "HumanEval":
        return [(row["prompt"] + row["canonical_solution"], "code")]
    if name == "MBPP":
        return [(row["text"], "prose"), (row["code"], "code")]
    raise ValueError(f"no fields for benchmark {name!r}")


def add_items(index: NgramIndex, name: str, rows: Sequence[dict]) -> dict:
    """Index ``rows`` and return the counts for the record: items, texts, texts too short to match."""
    texts = short = 0
    for row in rows:
        pairs = item_texts(name, row)
        if not pairs:
            raise ValueError(f"{name}: no text in a row with fields {sorted(row)}")
        for text, kind in pairs:
            texts += 1
            short += not index.add(text, kind, name)
    return {"items": len(rows), "texts": texts, "texts_too_short": short}


def build_index(cache: Path, flores: Path) -> tuple[NgramIndex, dict]:
    """Download the benchmarks to ``cache`` and index them with FLORES devtest. Return the index and its record."""
    from huggingface_hub import hf_hub_download

    from bda.tokenizer.flores import LANGS

    index, record = NgramIndex(), {}
    for name, (repo, revision, files) in BENCHMARKS.items():
        try:
            rows = []
            for file in files:
                folder = Path(cache) / repo.replace("/", "--")
                rows += _rows(Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision, local_dir=folder)))
            record[name] = {"repo": repo, "revision": revision, "files": len(files), **add_items(index, name, rows)}
        except Exception as error:  # noqa: BLE001 - a set that cannot be read is recorded, not substituted
            index.not_indexed[name] = type(error).__name__  # the type only: a message can hold a path or a token
            record[name] = {"repo": repo, "revision": revision, "not indexed": type(error).__name__}
    try:
        short, sentences = 0, 0
        for code in LANGS:
            path = Path(flores) / "flores200_dataset" / "devtest" / f"{code}.devtest"
            for line in path.read_text("utf-8").splitlines():
                sentences += 1
                short += not index.add(line, "prose", FLORES)
        record[FLORES] = {"languages": len(LANGS), "items": sentences, "texts": sentences, "texts_too_short": short}
    except OSError as error:
        index.not_indexed[FLORES] = type(error).__name__
        record[FLORES] = {"not indexed": type(error).__name__}
    return index, record


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the benchmark n-gram index.")
    parser.add_argument("--out", type=Path, default=Path("data/bench_index.pkl"))
    parser.add_argument("--cache", type=Path, default=Path("data/bench"))
    parser.add_argument("--flores", type=Path, default=Path("data/flores200"))
    parser.add_argument("--record", type=Path, default=Path("experiments/E1/results/bench_index.json"))
    parser.add_argument("--if-incomplete", action="store_true", help="do nothing if --out already holds every set")
    args = parser.parse_args(argv)
    if args.if_incomplete and args.out.exists() and not missing_sets(NgramIndex.load(args.out)):
        print(f"{args.out} is complete")
        return
    index, record = build_index(args.cache, args.flores)
    index.save(args.out)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    meta = {"n": index.n, "code_n": index.code_n, "benchmarks": record,
            "ngrams": {kind: len(table) for kind, table in index.grams.items()}}
    args.record.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
