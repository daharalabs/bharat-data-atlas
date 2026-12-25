"""B0's training pools and held-out evaluation slices, as ``bda-shard-v1`` shards (spec decision 8).

``python -m bda.proxy.pools --config experiments/B0/pools.yaml --out data/B0 [--tokenizer PATH]``

**Train pools** go to ``<out>/shards/train/``: one shard for FineWeb-Edu, one for the eight code languages in equal
token shares, one each for FineMath and peS2o, and one per Indic language. The Indic sizes are E4's alpha 0.3 shares
(``indic_shares``). A pool takes documents until it reaches its token target; a source that runs out first is an error.

**Eval slices** go to ``<out>/shards/eval/``, each of up to the same number of documents, scored in full. A document is
left out if it is in a train pool (``text_hash``), if at least half of its distinct 8-word shingles are in one train
document (``contained_in``), or if it duplicates a document already in this or an earlier slice (``NearDupIndex``,
Jaccard 0.8). The slice is filled from further candidates; one whose source runs out keeps fewer, and records it. The
built shards of both splits are decoded and compared again at the end (``shard_hashes``).

Nothing under ``<out>`` is committed to the public repo. Only the summary (counts and manifest sha256s, no text and no
local paths) is.
"""

import argparse
import fnmatch
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from functools import lru_cache
from itertools import batched, pairwise
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

from bda.atlas.registry import load_registry
from bda.audit.dup import NearDupIndex, shingles
from bda.fetch.sample import sample_source
from bda.proxy.shards import ShardInfo, discover_shards, open_shard, shard_set_sha256, verify_shard, write_shard
from bda.tokenizer.corpus import NEWLINE
from bda.tokenizer.e4b import load_proxy_tokenizer

SUMMARY = Path("experiments/B0/results/pools.json")
_BATCH_DOCS = 1_000
CONTAINED_WORDS = 8  # the shingle size of the containment screen
CONTAINED_SHARE = 0.5  # an eval document with this share of its shingles in one train document is left out

Docs = Iterable[tuple[str, str]]  # (doc_id, text)


def text_hash(text: str) -> str:
    """The sha256 of the NFC text with every run of whitespace made one space: how train and eval are compared."""
    return hashlib.sha256(" ".join(unicodedata.normalize("NFC", text).split()).encode("utf-8")).hexdigest()


_VILLAGE = re.compile(r"\bvillages?\b", re.IGNORECASE)


@lru_cache
def _places_pattern(places: tuple[str, ...]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(map(re.escape, ("India", *places))) + r")\b")


def india_knowledge(article: dict, places: list[str]) -> bool:
    """Whether the article's first paragraph has "India" or one of ``places``, as whole words and in that case."""
    paragraph = article["text"].strip().split("\n\n", 1)[0]
    return _places_pattern(tuple(places)).search(paragraph) is not None


def indic_shares(e4_manifest: Path) -> dict[str, float]:
    """The share of each Indic language in E4's alpha 0.3 corpus, renormalised to sum to 1."""
    parts = json.loads(Path(e4_manifest).read_text(encoding="utf-8"))["parts"]
    shares = {name: part["share"] for name, part in parts.items() if part["domain"] == "indic"}
    total = sum(shares.values())
    return {name: share / total for name, share in shares.items()}


def _tokenizer(path: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.encode_special_tokens = True  # as write_shard: "<|endoftext|>" written in a document is text
    return tokenizer


def _doc_id(source: str, text: str) -> str:
    return hashlib.sha256(f"{source}\x00{text}".encode()).hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def until_tokens(docs: Docs, tokenizer: Tokenizer, need: int, name: str) -> Iterator[tuple[str, str]]:
    """The documents up to and including the one that brings their tokens, EOS included, to ``need``. Empty ones are
    passed over. A source that ends first is a ``ValueError``.
    """
    total = 0
    for batch in batched(docs, _BATCH_DOCS):
        kept = [(doc_id, text) for doc_id, text in batch if text.strip()]
        encodings = tokenizer.encode_batch_fast([text for _, text in kept], add_special_tokens=False)
        for document, encoding in zip(kept, encodings, strict=True):
            yield document
            total += len(encoding.ids) + 1
            if total >= need:
                return
    raise ValueError(f"{name}: the source ran out at {total:,} of {need:,} tokens")


def _round_robin(streams: Iterable[Iterator]) -> Iterator:
    streams = list(streams)
    while streams:
        for stream in list(streams):
            if (item := next(stream, None)) is None:
                streams.remove(stream)
            else:
                yield item


def shard_texts(shards: list[ShardInfo], tokenizer_path: Path) -> Iterator[str]:
    """Every document in ``shards``, decoded from the tokens themselves."""
    tokenizer = _tokenizer(tokenizer_path)
    for info in shards:
        tokens, offsets = open_shard(info)
        for spans in batched(pairwise(offsets), _BATCH_DOCS):
            ids = [tokens[start:end - 1].tolist() for start, end in spans]  # without the EOS
            yield from tokenizer.decode_batch(ids, skip_special_tokens=False)


def shard_hashes(shards: list[ShardInfo], tokenizer_path: Path) -> set[str]:
    """``text_hash`` of every document in ``shards``."""
    return set(map(text_hash, shard_texts(shards, tokenizer_path)))


class ContainmentIndex:
    """``documents`` by their distinct ``CONTAINED_WORDS``-word shingles, to ask of a text which of them it holds. A
    document shorter than that is one shingle, of all its words.
    """

    def __init__(self, documents: Mapping[str, str]):
        self._sizes: dict[str, int] = {}
        self._holders: defaultdict[int, list[str]] = defaultdict(list)  # which documents have a shingle
        for key, text in documents.items():
            grams = {hash(gram) for gram in shingles(text, CONTAINED_WORDS)}
            self._sizes[key] = len(grams)
            for gram in grams:
                self._holders[gram].append(key)

    def overlap(self, text: str) -> tuple[set[str], set[str]]:
        """``(held, holding)``: the keys of the documents that have at least ``CONTAINED_SHARE`` of their shingles in
        ``text``, and of those in which at least that share of ``text``'s own shingles lie.
        """
        grams = {hash(gram) for gram in shingles(text, CONTAINED_WORDS)}
        hits: Counter = Counter()
        for gram in filter(self._holders.__contains__, grams):
            hits.update(self._holders[gram])
        return ({key for key, count in hits.items() if count >= CONTAINED_SHARE * self._sizes[key]},
                {key for key, count in hits.items() if count >= CONTAINED_SHARE * len(grams)})

    def held_by(self, text: str) -> set[str]:
        """The keys of the documents that have at least ``CONTAINED_SHARE`` of their shingles in ``text``."""
        return self.overlap(text)[0]


def containing(documents: Mapping[str, str], texts: Iterable[tuple[str, str]]) -> Iterator[tuple[str, set[str]]]:
    """For each ``(doc_id, text)`` of ``texts`` that holds some of ``documents`` (``ContainmentIndex.held_by``), in
    order: its id and their keys.
    """
    index = ContainmentIndex(documents)
    for doc_id, text in texts:
        if held := index.held_by(text):
            yield doc_id, held


def contained_in(documents: Mapping[str, str], texts: Iterable[str]) -> set[str]:
    """The keys of ``documents`` that have at least ``CONTAINED_SHARE`` of their distinct ``CONTAINED_WORDS``-word
    shingles in one of ``texts``. A document shorter than that is one shingle, of all its words.
    """
    return set().union(*(held for _, held in containing(documents, enumerate(texts))))


def _atlas_status(cfg: dict) -> dict[str, str]:
    return {source.id: source.status for source in load_registry(Path(cfg["registry"]))}


def _terms(entry: dict, status: dict[str, str]) -> dict:
    """What a shard records about its source. ``status`` is the atlas one, None for a source the atlas does not have."""
    return {"source": entry["source"], "licence": entry["licence"],
            "research_only": bool(entry.get("research_only")), "status": status.get(entry["source"])}


# --------------------------------------------------------------------------------------------------------- train pools


def _train_packs(cfg: dict, shares: dict[str, float]) -> list[dict]:
    indic = cfg["train"]["indic"]
    return [*cfg["train"]["packs"],
            *({**indic, "name": f"{indic['source']}.{lang}", "tokens": math.ceil(indic["tokens"] * share),
               "pools": [lang], "lang": lang} for lang, share in shares.items())]


def _pool_docs(path: Path, source: str) -> Iterator[tuple[str, str]]:
    """The documents of an E4 pool file: one a line, U+2028 standing for the newlines inside it."""
    with path.open(encoding="utf-8", newline="\n") as file:
        for line in file:
            text = line.removesuffix("\n").replace(NEWLINE, "\n")
            yield _doc_id(source, text), text


def _pool_record(folder: Path, name: str, e4_parts: dict) -> dict:
    """Where a pool came from: the E4 corpus manifest's source and the pool's own record, checked against the file."""
    meta = json.loads((folder / f"{name}.pool.json").read_text(encoding="utf-8"))
    size = (folder / f"{name}.txt").stat().st_size
    if size != meta["bytes"]:
        raise ValueError(f"{name}: the pool has {size} bytes, not the {meta['bytes']} of its record")
    source = e4_parts.get(name, {}).get("source", {})
    return {"pool": f"{name}.txt", "sample_sha256": meta["key"]["sample_sha256"],
            **{key: source[key] for key in ("hf_id", "revision", "config", "split") if source.get(key) is not None}}


def _parquet_docs(path: Path) -> Iterator[tuple[str, str]]:
    for batch in pq.ParquetFile(path).iter_batches(_BATCH_DOCS, columns=["doc_id", "text"]):
        yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)


def _sample(cfg: dict, pack: dict, folder: Path) -> tuple[Path, dict]:
    """The registry sample of a pack, drawn once: a parquet with the settings asked for is kept."""
    source = {entry.id: entry for entry in load_registry(Path(cfg["registry"]))}[pack["source"]]
    wanted = {"revision": source.sample["revision"], **pack["sample"]}
    if data_files := source.sample.get("data_files"):
        wanted["files"] = [data_files] if isinstance(data_files, str) else list(data_files)
    path = folder / f"{source.id}.parquet"
    manifest = path.with_suffix(".manifest.json")
    record = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() and path.exists() else {}
    if any(record.get(key) != value for key, value in wanted.items()) or record["sha256"] != _file_sha256(path):
        sample_source(source, folder, **pack["sample"])
        record = json.loads(manifest.read_text(encoding="utf-8"))
    return path, {key: record[key] for key in ("hf_id", "revision", "files", "seed", "max_chars", "rows", "chars",
                                               "sha256")}


def build_train_pools(cfg: dict, tokenizer_path: Path, out: Path) -> list[ShardInfo]:
    """Write ``<out>/shards/train/<pack>`` for every pack of ``cfg`` and every Indic language; return the shards.

    Each holds at least its target tokens, and no more than one document past it (one for each pool it is made of).
    """
    out, train = Path(out), cfg["train"]
    tokenizer = _tokenizer(tokenizer_path)
    status = _atlas_status(cfg)
    folder = Path(train["e4_pool"])
    e4_parts = json.loads(Path(train["e4_manifest"]).read_text(encoding="utf-8"))["parts"]
    shards = []
    for pack in _train_packs(cfg, indic_shares(train["e4_manifest"])):
        name, need, started = pack["name"], pack["tokens"], time.monotonic()
        if "pools" in pack:
            quota = math.ceil(need / len(pack["pools"]))
            records = [_pool_record(folder, pool, e4_parts) for pool in pack["pools"]]
            docs = _round_robin(until_tokens(_pool_docs(folder / f"{pool}.txt", pack["source"]), tokenizer, quota,
                                             f"{name} ({pool})") for pool in pack["pools"])
        else:
            path, record = _sample(cfg, pack, out / "samples")
            records, docs = [record], until_tokens(_parquet_docs(path), tokenizer, need, name)
        sources = [{**_terms(pack, status), "need_tokens": need, **record} for record in records]
        info = write_shard(docs, tokenizer_path, out / "shards" / "train" / name, pack_id=name, lane=pack["lane"],
                           split="train", source_id=pack["source"], lang=pack.get("lang"), sources=sources)
        if info.token_count < need:
            raise RuntimeError(f"{name}: the shard has {info.token_count:,} tokens, fewer than {need:,}")
        print(f"train {name}: {info.doc_count:,} documents, {info.token_count:,} tokens "
              f"(target {need:,}), {time.monotonic() - started:.0f} s", flush=True)
        shards.append(info)
    return shards


# ---------------------------------------------------------------------------------------------------------- eval slices


def _eval_specs(cfg: dict) -> list[dict]:
    """One entry per slice: the ``fineweb2`` entry becomes one slice for each of its languages."""
    specs = []
    for entry in cfg["eval"]["slices"]:
        if entry["kind"] != "fineweb2":
            specs.append(entry)
            continue
        specs += [{**entry, "name": f"{entry['name']}.{lang}", "lang": lang, "split": split}
                  for lang, split in entry["splits"].items()]
    return specs


def expected_names(cfg: dict, shares: dict[str, float]) -> tuple[list[str], list[str]]:
    """The names of the train and eval shards ``cfg`` asks for."""
    return ([pack["name"] for pack in _train_packs(cfg, shares)], [spec["name"] for spec in _eval_specs(cfg)])


def _repo_names(block: dict, pattern: str) -> list[str]:
    """The files matching ``pattern`` in the repo at its revision, or under ``root`` (a local copy, for tests)."""
    if "root" in block:
        found = [path.relative_to(block["root"]).as_posix() for path in Path(block["root"]).glob(pattern)]
    else:
        files = HfApi().list_repo_files(block["hf_id"], repo_type="dataset", revision=block["revision"])
        found = fnmatch.filter(files, pattern)
    if not found:
        raise FileNotFoundError(f"no files match {pattern!r}")
    return sorted(found)


def _repo_file(block: dict, name: str, cache: Path) -> Path:
    if "root" in block:
        return Path(block["root"]) / name
    return Path(hf_hub_download(block["hf_id"], name, repo_type="dataset", revision=block["revision"],
                                cache_dir=cache))


def _column(path: Path, name: str) -> Iterator[str]:
    for batch in pq.ParquetFile(path).iter_batches(_BATCH_DOCS, columns=[name]):
        yield from batch.column(0).to_pylist()


def _shuffled(documents: list, seed: int, name: str) -> list:
    random.Random(f"{seed}:{name}").shuffle(documents)
    return documents


def _new_documents(texts: Iterable[str | None], source: str) -> list[tuple[str, str]]:
    normalised = (unicodedata.normalize("NFC", text or "") for text in texts)
    return [(_doc_id(source, text), text) for text in normalised if text.strip()]


Group = tuple[str, int, list[tuple[str, str]]]  # what it is, how many to take, the candidates in order


def _fineweb2(spec: dict, cfg: dict, cache: Path) -> tuple[list[Group], list[dict]]:
    """The test split in a seeded order, without the documents E5 drew from it."""
    name, wanted, lang = spec["name"], cfg["eval"]["docs_per_slice"], spec["lang"]
    used = set()
    for pattern in spec["exclude"]:
        used |= {text_hash(text) for text in _column(Path(pattern.format(lang=lang)), "text")}
    files = _repo_names(spec, spec["files"].format(split=spec["split"]))
    texts = [text for file in files for text in _column(_repo_file(spec, file, cache), "text")]
    documents = [(doc_id, text) for doc_id, text in _new_documents(texts, spec["source"])
                 if text_hash(text) not in used]
    record = {**{key: spec[key] for key in ("hf_id", "revision") if key in spec}, "files": files,
              "rows": len(texts), "left_after_e5": len(documents)}
    return [(name, wanted, _shuffled(documents, cfg["seed"], name))], [record]


def _spare(spec: dict, cfg: dict, cache: Path) -> tuple[list[Group], list[dict]]:
    """E5's spare documents, which must be exactly those its ``spare_ids.json`` lists."""
    name = spec["name"]
    listed = json.loads(Path(spec["spare_ids"]).read_text(encoding="utf-8"))
    path = Path(spec["slices"]) / f"{name}_spare.parquet"
    documents = list(_parquet_docs(path))
    if [doc_id for doc_id, _ in documents] != listed[name]:
        raise ValueError(f"{name}: the documents of {path.name} are not those listed in spare_ids.json")
    record = {**{key: listed[key] for key in ("hf_id", "revision") if key in listed}, "file": path.name,
              "sha256": _file_sha256(path)}
    return [(name, cfg["eval"]["docs_per_slice"], documents)], [record]


def spread(names: list[str], count: int) -> list[str]:
    """``count`` of ``names``, evenly spaced: the middle one of each of ``count`` equal stretches."""
    return [names[int((number + 0.5) * len(names) / count)] for number in range(count)]


def _quota(wanted: int, parts: int, number: int) -> int:
    """The share of ``wanted`` of part ``number``: equal, the first parts one more if it does not divide."""
    return wanted // parts + (number < wanted % parts)


def _wikipedia(spec: dict, cfg: dict, cache: Path) -> tuple[list[Group], list[dict]]:
    """The articles about India (``india_knowledge``) of ``scan_files`` files of the repo's, evenly spaced by file
    number (each file is sorted by page id); each file gives an equal share of the slice.
    """
    name, wanted = spec["name"], cfg["eval"]["docs_per_slice"]
    files = spread(_repo_names(spec, spec["files"]), spec["scan_files"])
    groups, records = [], []
    for number, file in enumerate(files):
        texts, rows = [], 0
        for text in _column(_repo_file(spec, file, cache), "text"):
            rows += 1
            if india_knowledge({"text": text}, spec["places"]):
                texts.append(text)
        documents = _shuffled(_new_documents(texts, spec["source"]), cfg["seed"], f"{name}:{file}")
        groups.append((Path(file).name, _quota(wanted, len(files), number), documents))
        records.append({**{key: spec[key] for key in ("hf_id", "revision") if key in spec}, "file": file, "rows": rows,
                        "matched": len(documents)})
    return groups, records


def _local(spec: dict, cfg: dict, cache: Path) -> tuple[list[Group], list[dict]]:
    """E3's documents: each file gives an equal share of the slice, the first files one more if it does not divide."""
    wanted, count = cfg["eval"]["docs_per_slice"], len(spec["paths"])
    groups, records = [], []
    for number, path in enumerate(map(Path, spec["paths"])):
        documents = _shuffled(list(_parquet_docs(path)), cfg["seed"], f"{spec['name']}:{path.name}")
        groups.append((path.name, _quota(wanted, count, number), documents))
        manifest = path.with_suffix(".manifest.json")
        source = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        records.append({**{key: source[key] for key in ("hf_id", "revision") if source.get(key) is not None},
                        "file": path.name, "sha256": _file_sha256(path)})
    return groups, records


_KINDS = {"fineweb2": _fineweb2, "spare": _spare, "wikipedia": _wikipedia, "parquet": _local}


Candidates = tuple[dict, list[Group], list[dict]]  # a slice's spec, its groups and their source records


def _select(slices: list[Candidates], train_hashes: set[str], near: set[str]) -> list[tuple[list, dict]]:
    """Fill each slice in turn from its candidates, in order. Return the documents of each, ``(doc_id, text, hash)``,
    and its counts: what was dropped before it filled, and how far each group was read.
    """
    kept = NearDupIndex()
    owner: list[str] = []  # the slice of each kept document
    selected = []
    for spec, groups, _ in slices:
        name = spec["name"]
        chosen, dropped = [], Counter(dropped_in_train=0, dropped_near_train=0, dropped_dup_in_slice=0,
                                      dropped_dup_cross_slice=0)
        taken_by, read = {}, []
        for label, quota, documents in groups:
            taken = position = 0
            while taken < quota and position < len(documents):
                doc_id, text = documents[position]
                position += 1
                if not text.strip():
                    continue
                key = text_hash(text)
                if key in train_hashes:
                    dropped["dropped_in_train"] += 1
                elif key in near:
                    dropped["dropped_near_train"] += 1
                elif (number := kept.add(text)) is not None:
                    dropped["dropped_dup_in_slice" if owner[number] == name else "dropped_dup_cross_slice"] += 1
                else:
                    owner.append(name)
                    chosen.append((doc_id, text, key))
                    taken += 1
            taken_by[label] = taken
            read.append(position)
        wanted = sum(quota for _, quota, _ in groups)
        counts = {"wanted": wanted, "n": len(chosen), **dropped, "taken_by_file": taken_by, "read": read}
        selected.append((chosen, counts))
    return selected


def _screen(slices: list[Candidates], train_hashes: set[str], train_shards: list[ShardInfo],
            tokenizer_path: Path) -> list[tuple[list, dict]]:
    """``_select``, with every document it keeps checked against the train documents for containment. A check reads all
    of the train pools, so candidates beyond those kept are checked with them.
    """
    checked: set[str] = set()
    near: set[str] = set()

    def check(candidates: Iterable[tuple[str, str]]) -> None:
        documents = {key: text for _, text in candidates if text.strip() and (key := text_hash(text)) not in checked}
        documents = {key: text for key, text in documents.items() if key not in train_hashes}
        if not documents:
            return
        started = time.monotonic()
        found = contained_in(documents, shard_texts(train_shards, tokenizer_path)) if train_shards else set()
        near.update(found)
        checked.update(documents)
        print(f"screened {len(documents):,} eval candidates against the train pools, {len(found):,} contained, "
              f"{time.monotonic() - started:.0f} s", flush=True)

    check(document for _, groups, _ in slices for _, quota, documents in groups
          for document in documents[:quota + quota // 4])
    while True:
        selected = _select(slices, train_hashes, near)
        unchecked = [(doc_id, text) for chosen, _ in selected for doc_id, text, key in chosen if key not in checked]
        if not unchecked:
            return selected
        ahead = [document for (_, groups, _), (_, counts) in zip(slices, selected, strict=True)
                 for (_, quota, documents), position in zip(groups, counts["read"], strict=True)
                 for document in documents[position:position + max(20, quota // 5)]]
        check([*unchecked, *ahead])


def build_eval_slices(cfg: dict, tokenizer_path: Path, train_hashes: set[str], out: Path, *,
                      train_shards: list[ShardInfo]) -> list[ShardInfo]:
    """Write ``<out>/shards/eval/<slice>`` for every slice of ``cfg``; return the shards.

    Documents whose ``text_hash`` is in ``train_hashes`` are left out, as are those contained in a document of
    ``train_shards`` and near duplicates of a document of this or an earlier slice. A source with fewer documents than
    its share is an error; one that runs out after those drops leaves its slice short. The built shards are checked
    again: a document shared with ``train_hashes``, or by two slices, is a ``RuntimeError``.
    """
    out = Path(out)
    status = _atlas_status(cfg)
    slices: list[Candidates] = []
    for spec in _eval_specs(cfg):
        groups, records = _KINDS[spec["kind"]](spec, cfg, out / "hf")
        for label, quota, documents in groups:
            if (usable := sum(bool(text.strip()) for _, text in documents)) < quota:
                raise ValueError(f"{spec['name']}: {label} has only {usable} documents, not the {quota} wanted")
        slices.append((spec, groups, records))
        print(f"eval {spec['name']}: candidates read", flush=True)
    shards = []
    for (spec, _, records), (chosen, counts) in zip(slices, _screen(slices, train_hashes, train_shards,
                                                                    tokenizer_path), strict=True):
        name = spec["name"]
        del counts["read"]
        if spec["kind"] == "wikipedia":
            counts["village_first_paragraph"] = sum(
                bool(_VILLAGE.search(text.strip().split("\n\n", 1)[0])) for _, text, _ in chosen)
        sources = [{**_terms(spec, status), **record} for record in records]
        sources[0]["screening"] = counts
        info = write_shard([(doc_id, text) for doc_id, text, _ in chosen], tokenizer_path,
                           out / "shards" / "eval" / name, pack_id=name, lane=spec["lane"], split="eval",
                           slice_name=name, source_id=spec["source"], lang=spec.get("lang"), sources=sources)
        if info.doc_count != counts["n"]:
            raise RuntimeError(f"{name}: the shard has {info.doc_count} documents, not {counts['n']}")
        print(f"eval {name}: {info.doc_count:,} of {counts['wanted']:,} documents, {info.token_count:,} tokens",
              flush=True)
        shards.append(info)
    if shared := shard_hashes(shards, tokenizer_path) & train_hashes:
        raise RuntimeError(f"train and eval share {len(shared)} documents")
    if (twice := sum(info.doc_count for info in shards) - len(shard_hashes(shards, tokenizer_path))):
        raise RuntimeError(f"{twice} documents are in the eval slices twice")
    return shards


# ------------------------------------------------------------------------------------------------------------- the run


def _output(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _check(root: Path, split: str, names: list[str], built: list[ShardInfo], tokenizer_sha256: str) -> None:
    """The shards on disk are the ones built, neither fewer nor more, and each one reads back whole."""
    found = discover_shards(root, split, tokenizer_sha256)
    if [info.stem.name for info in found] != sorted(names) or found != sorted(built, key=lambda i: i.stem.name):
        raise RuntimeError(f"{split}: expected the shards {sorted(names)}, found {[i.stem.name for i in found]}; "
                           f"delete the stale files under {root}")
    for info in found:
        verify_shard(info)


def _summary(cfg: dict, out: Path, tokenizer_sha256: str, train: list[ShardInfo], evals: list[ShardInfo],
             distinct: int, shared: int) -> dict:
    shards = []
    for info in (*train, *evals):
        manifest = json.loads(info.stem.with_name(info.stem.name + ".json").read_text(encoding="utf-8"))
        sources = manifest["sources"]
        screening = sources[0].pop("screening", None)
        row = {"split": info.split, "name": info.stem.name, "lane": info.lane, "tokens": info.token_count,
               "docs": info.doc_count, "bytes": info.stem.with_name(info.stem.name + ".bin").stat().st_size,
               "manifest_sha256": info.manifest_sha256, "path": info.stem.relative_to(out).as_posix(),
               **{key: sources[0][key] for key in ("licence", "research_only", "status")}, "sources": sources}
        if screening:
            row["screening"] = screening
        if info.split == "train":
            row["need_tokens"] = sources[0]["need_tokens"]
        shards.append(row)
    lanes = Counter()
    for info in train:
        lanes[info.lane] += info.token_count
    return {
        "setup": {
            "what": "B0 train pools and held-out eval slices as bda-shard-v1 shards",
            "data": "E4's pools, a new peS2o sample, E5's spare documents, FineWeb-2 test, English Wikipedia and E3's "
                    "documents; revisions per shard under sources",
            "tokenizer_sha256": tokenizer_sha256, "seed": cfg["seed"], "docs_per_slice": cfg["eval"]["docs_per_slice"],
            "hardware": _output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine(),
            "date": datetime.now(UTC).date().isoformat(), "run": "experiments/B0/run_pools.sh", "tag": "measured",
        },
        "train_eval_intersection": shared,
        "train_distinct_documents": distinct,
        "train_tokens_by_lane": dict(lanes),
        "indic_shares": indic_shares(cfg["train"]["e4_manifest"]),
        "shard_set_sha256": {"train": shard_set_sha256(train), "eval": shard_set_sha256(evals)},
        "shards": shards,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("experiments/B0/pools.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/B0"))
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--tokenizer", type=Path, help="default: the proxy tokenizer of E4b's record")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.tokenizer:
        tokenizer, sha256 = args.tokenizer, _file_sha256(args.tokenizer)
    else:
        tokenizer, sha256 = load_proxy_tokenizer()
    started = time.monotonic()
    train = build_train_pools(cfg, tokenizer, args.out)
    hashes = shard_hashes(train, tokenizer)
    print(f"train documents: {len(hashes):,} distinct, {time.monotonic() - started:.0f} s so far", flush=True)
    evals = build_eval_slices(cfg, tokenizer, hashes, args.out, train_shards=train)
    shared = len(shard_hashes(evals, tokenizer) & hashes)
    print(f"train ∩ eval documents: {shared}", flush=True)
    train_names, eval_names = expected_names(cfg, indic_shares(cfg["train"]["e4_manifest"]))
    _check(args.out / "shards", "train", train_names, train, sha256)
    _check(args.out / "shards", "eval", eval_names, evals, sha256)
    summary = _summary(cfg, args.out, sha256, train, evals, len(hashes), shared)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(train)} train and {len(evals)} eval shards verified; wrote {args.summary} "
          f"({time.monotonic() - started:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
