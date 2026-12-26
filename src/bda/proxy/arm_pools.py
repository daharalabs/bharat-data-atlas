"""E6's arm pools: for each arm of ``experiments/E6/arms.yaml`` a new sample of its source, screened against B0's eval
slices and written as ``bda-shard-v1`` shards beside copies of B0's, the arm's mix, and the E6 ``pools.json``.

    python -m bda.proxy.arm_pools --list | --arm <id> | --summary | --check | --scripts   (experiments/E6/run_pools.sh)

**Size.** A run of B0's length draws 10% of its tokens from the arm's lane, and a pool holds 1.1 times what is drawn
from it (``arm_need``). The packs are ``<source>.<lang>`` (``<source>`` for one of one language): E4's alpha 0.3 shares
over the arm's languages, or the source's own mix.

**Short languages (ruling R-M4-5, clarified 25 Dec 2026, before any pool was built).** A language that cannot supply
its share at the 1.1 rule keeps all it can supply; only the unmet remainder goes to the arm's other languages, in
proportion to their shares (``redistribute``). An arm whose languages together cannot fill its lane is
``supply_limited``: it gets no shards and no mix. A sample that ``max_chars`` cut is not a short source: it is drawn
again, twice as large.

**Declared script (ruling R-M4-14).** An arm in ``SCRIPT_FILTER`` keeps only the documents with that share of their
letters in the scripts of its languages, before any screening or counting (``wrong_script``): the Supreme Court mirror
mixes translated and garbled judgments into the English ones. An arm in ``GARBLE_FILTER`` then loses its garbled
documents (R-M4-16, ``garbled``): a PDF font without a text map leaves Private Use code points, and a legacy Indic font
reads as Latin letters with none of English's common words.

**Screening.** A train document is dropped if it has the text of an eval document (``pools.text_hash``), if it holds at
least half of some eval document's distinct 8-word shingles, or if the pool has it already. Sansad's documents are
screened whole, then cut to one window of pages (``page_window``). The built shards are decoded and screened again.
A document most of whose own shingles lie in one eval document is dropped too (a ``fragment``, ruling R-M4-6), and an
arm that promises it (``screens_near_duplicates``) keeps one of each pair of near duplicates (R-M4-7).

**The dilution control (ruling R-M4-18, 26 Dec 2026).** The arm of ``role: control`` is more of B0's own Indic lane: the
same source, revision and alpha 0.3 shares, drawn with its own ``seed`` into its own packs (``pack``:
``control-fineweb2.<lang>``), so B0's are untouched. Before the screens above it also loses every document that B0
trains on (by id or text, ``b0_train``) or that E5 held out of FineWeb-2 (``e5_held_out``).

Nothing under ``--out`` is committed. The mixes and the summary (counts and sha256s, no text, no local paths) are.
"""
import argparse
import json
import math
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import regex
import yaml

from bda.atlas.registry import Source, load_registry
from bda.audit.dup import NearDupIndex
from bda.audit.script import script_counts, script_profile
from bda.audit.text import words
from bda.fetch import extra
from bda.fetch.sample import SHUFFLE_BUFFER, sample_source
from bda.proxy import CONTROL_ROLE, pools
from bda.proxy.capacity import SUPPLY_MARGIN, required_pool_tokens
from bda.proxy.kaggle import SHARD_SUFFIXES, load_inputs, verify_inputs
from bda.proxy.shards import ShardInfo, discover_shards, shard_set_sha256, write_shard
from bda.tokenizer.e4b import load_proxy_tokenizer

ARM_FRACTION = 0.10  # of a run's tokens
POOL_MARGIN = SUPPLY_MARGIN
RUN_TOKENS = 99_991_552  # B0's
SEED = 1234
OVERSAMPLE = 1.5  # characters sampled, over what the pool is expected to take
MAX_REDRAWS = 4
MIN_FREE_GIB = 15
# characters per proxy token: the highest of the sources measured on E1's samples (200 documents each, 2026-12-25)
CHARS_PER_TOKEN = {"hi": 3.4, "bn": 3.65, "mr": 3.6, "te": 3.3, "ta": 4.0, "gu": 3.1, "ur": 3.2, "kn": 3.45, "or": 3.3,
                   "ml": 3.6, "pa": 3.2, "as": 3.05, "en": 4.5}
SCRIPT_OF = {"en": "Latin", "hi": "Devanagari", "mr": "Devanagari", "bn": "Bengali", "as": "Bengali", "te": "Telugu",
             "ta": "Tamil", "gu": "Gujarati", "ur": "Arabic", "kn": "Kannada", "or": "Oriya", "ml": "Malayalam",
             "pa": "Gurmukhi"}
# source -> the least share of a document's letters in its arm's declared scripts for it to be kept (R-M4-14)
SCRIPT_FILTER = {"supreme-court-judgments": 0.95}
# sources whose garbled documents are dropped (R-M4-16; English sources only: STOPWORDS are English's)
GARBLE_FILTER = frozenset({"supreme-court-judgments"})
MAX_UNKNOWN_SHARE = 0.05  # of the visible characters: Private Use, unassigned and other Unknown-script code points
MIN_STOPWORD_SHARE = 0.12  # of the words; the court's documents fall under 0.08 or over 0.15 (build review)
STOPWORDS = frozenset({"the", "of", "and", "to", "in", "a", "is", "that", "was", "for", "on", "by", "be", "it", "as"})
_UNKNOWN = regex.compile(r"\p{Script=Unknown}")
_UNSEEN = regex.compile(r"[\s\p{Cc}\p{Cf}]")
PAGE_WINDOW_CHARS = 50_000
PAGE_WINDOW_SOURCES = frozenset({"sansad-debates"})
# Sansad's documents average about 360k characters and give at most PAGE_WINDOW_CHARS each (estimate)
RAW_FACTOR = {"sansad-debates": 8}
_PAGE = re.compile(r"<!--\s*page:\s*\d+\s*-->")
_RECORD_KEYS = ("source_id", "hf_id", "revision", "config", "split", "lang", "url", "map_url", "map_sha256",
                "data_files", "files", "files_wanted", "files_listed", "seed", "max_chars", "shuffle_buffer",
                "tokens_wanted", "max_bytes", "bytes_read", "rows_scanned", "excluded", "exclude_ids_sha256", "rows",
                "chars", "bytes", "short_by_chars", "shards", "shards_used", "replacements", "sha256")

ARMS = Path("experiments/E6/arms.yaml")
MIX_DIR = Path("experiments/E6/arms")
RESULTS = Path("experiments/E6/results/pools.json")
OUT = Path("data/E6")
B0_ROOT = Path("data/B0")
B0_POOLS = Path("experiments/B0/results/pools.json")
B0_MIX = Path("experiments/B0/mix.yaml")
REGISTRY = Path("atlas/sources.yaml")
E4_MANIFEST = Path("experiments/E4/results/manifests/alpha0.3.corpus_manifest.json")
E5_SLICES = Path("data/E5/slices")
E5_SPARE_IDS = Path("experiments/E5/results/manifests/spare_ids.json")
# E5's FineWeb-2 documents, which B0's eval slices leave out too (experiments/B0/pools.yaml)
E5_HELD_OUT = ("indic_web.*.parquet", "stopwords.*.parquet")

Doc = tuple[str, str, str | None]  # (doc_id, text, lang)


def require_free_disk(path: Path, min_gib: int = MIN_FREE_GIB) -> None:
    """Raise ``RuntimeError`` if the volume of ``path`` has less than ``min_gib`` GiB free."""
    here = next(p for p in (Path(path).absolute(), *Path(path).absolute().parents) if p.exists())
    if (free := shutil.disk_usage(here).free) < min_gib * 2**30:
        raise RuntimeError(f"only {free / 2**30:.1f} GiB free: stop below {min_gib} GiB")


def load_arms(path: Path = ARMS) -> list[dict]:
    """The included arms of the arm table, in its order."""
    return [arm for arm in yaml.safe_load(Path(path).read_text(encoding="utf-8")) if arm["included"]]


# --------------------------------------------------------------------------------------------------------------- sizes


def arm_need(run_tokens: int = RUN_TOKENS) -> int:
    """The tokens an arm's pools must hold together: ``POOL_MARGIN`` times ``ARM_FRACTION`` of a run."""
    return required_pool_tokens(ARM_FRACTION * run_tokens, POOL_MARGIN)


def pack_prefix(arm: dict) -> str:
    """The name of the arm's packs: its source, or ``pack`` where B0 has packs of that source already."""
    return arm.get("pack", arm["source"])


def pack_name(arm: dict, lang: str) -> str:
    return pack_prefix(arm) if arm["split"] == "single" else f"{pack_prefix(arm)}.{lang}"


def _renormalised(languages: Iterable[str], shares: Mapping[str, float]) -> dict[str, float]:
    found = {lang: shares[lang] for lang in languages if shares.get(lang, 0) > 0}
    total = math.fsum(found.values())
    return {lang: share / total for lang, share in found.items()}


def arm_targets(arm: dict, shares: Mapping[str, float], *, run_tokens: int = RUN_TOKENS) -> dict[str, int]:
    """Pack -> tokens: the arm's pool split by ``shares``, renormalised over the arm's languages."""
    return {pack_name(arm, lang): required_pool_tokens(ARM_FRACTION * run_tokens * share, POOL_MARGIN)
            for lang, share in _renormalised(arm["languages"], shares).items()}


def redistribute(arm: dict, shares: Mapping[str, float], available: Mapping[str, int], *,
                 run_tokens: int = RUN_TOKENS) -> tuple[dict[str, int], dict[str, float], list[str]]:
    """``(targets, shares, short)`` by R-M4-5, given the tokens each language can supply: language -> tokens of its
    pool, language -> its share of the arm's lane (the mix's pack weights) and the languages that are short.

    A short language keeps all it can supply, so its share is that supply over ``POOL_MARGIN`` times what the lane
    draws. Only the unmet remainder goes to the others, in proportion to their shares; capping one only raises what the
    others hold, so the order does not matter. A language with nothing gets no pool. If together they cannot fill the
    lane at the margin, the targets and shares are empty (``supply_limited``).
    """
    need = ARM_FRACTION * run_tokens * POOL_MARGIN
    base = _renormalised(arm["languages"], shares)
    short: set[str] = set()
    while others := {lang: share for lang, share in base.items() if lang not in short}:
        rest = need - sum(available.get(lang, 0) for lang in short)
        total = math.fsum(others.values())
        holds = {lang: rest * share / total for lang, share in others.items()}
        newly = {lang for lang, tokens in holds.items() if available.get(lang, 0) < math.ceil(round(tokens, 3))}
        if not newly:
            break
        short |= newly
    listed = [lang for lang in base if lang in short]
    if not others:
        return {}, {}, listed
    holds |= {lang: available.get(lang, 0) for lang in short}
    kept = [lang for lang in base if holds[lang] > 0]
    targets = {lang: math.ceil(round(holds[lang], 3)) for lang in kept}
    return targets, {lang: holds[lang] / need for lang in kept}, listed


def draw_sizes(arm: dict, shares: Mapping[str, float], *, run_tokens: int = RUN_TOKENS) -> dict[str | None, int]:
    """What to draw of an arm: language (None for one draw of all the source) -> ``max_chars`` of its sample."""
    need, factor = arm_need(run_tokens), OVERSAMPLE * RAW_FACTOR.get(arm["source"], 1)
    if arm["split"] in ("natural", "single"):
        cpt = (extra.INDIAN_ENGLISH_CHARS_PER_TOKEN if arm["fetch"] == "indian_english"
               else max(CHARS_PER_TOKEN[lang] for lang in arm["languages"]))
        return {None: math.ceil(need * cpt * factor)}
    targets = arm_targets(arm, shares, run_tokens=run_tokens)
    return {lang: math.ceil(targets[pack_name(arm, lang)] * CHARS_PER_TOKEN[lang] * factor)
            for lang in arm["languages"] if pack_name(arm, lang) in targets}


# --------------------------------------------------------------------------------------------------------------- draws


@dataclass
class Draw:
    docs: list[Doc]
    capped: bool  # max_chars stopped it: the source has more
    short_by_chars: int  # what a fetcher could not fill (HPLT, Indian English)
    record: dict  # where it came from, for the shard's sources


def _read(path: Path, lang: str | None) -> list[Doc]:
    table = pq.read_table(path, columns=["doc_id", "text", "lang"]).to_pydict()
    return [(doc_id, text, row_lang or lang)
            for doc_id, text, row_lang in zip(table["doc_id"], table["text"], table["lang"], strict=True)]


def _manifest(path: Path) -> dict:
    return json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))


def _unretried(manifest: dict) -> bool:
    """Whether an HPLT sample has a file that ran out and was not read a second time (one drawn before R-M4-13)."""
    return any(s.get("short_by_chars") and s.get("tries", 1) < 2 for s in manifest.get("shards", []))


def _cached(path: Path, wanted: dict, size_key: str, sizes: set[int]) -> bool:
    """Whether the sample at ``path`` is the one asked for: every setting of ``wanted``, ``size_key`` one of ``sizes``
    (the size asked for, or what drawing it again left), and the file its manifest describes."""
    if not (path.is_file() and path.with_suffix(".manifest.json").is_file()):
        return False
    record = _manifest(path)
    differ = [key for key, value in wanted.items() if record.get(key) != value]
    if record.get(size_key) not in sizes:
        differ.append(size_key)
    if record["sha256"] != pools._file_sha256(path):
        differ.append("sha256")
    if differ:
        print(f"{path}: the cached sample differs in {differ}; drawing again", flush=True)
    return not differ


def drawer(arm: dict, src: Source, folder: Path, *, seed: int = SEED) -> Callable[[str | None, int], Draw]:
    """``draw(lang, max_chars)`` of the arm: its source's fetcher, the sample kept under ``folder``. A kept sample is
    read again only if every setting that changes it is the same (``_cached``)."""
    folder, fetch = Path(folder), arm["fetch"]
    only = arm["languages"][0] if len(arm["languages"]) == 1 else None

    def sampled(lang: str | None, max_chars: int) -> Path:
        stem = src.id if lang is None else f"{src.id}.{lang}"
        redraws = [max_chars * 2**attempt for attempt in range(MAX_REDRAWS + 1)]
        if fetch == "hplt":
            path = folder / f"{stem}.parquet"
            wanted = {"seed": seed, "map_sha256": extra.HPLT_MAP_SHA256.get(src.sample["lang_codes"][lang]),
                      "files_wanted": extra.HPLT_SHARDS}
            # drawn again if it is short, or has a short file never read twice: a stream may have been cut
            if (_cached(path, wanted, "max_chars", set(redraws)) and not _manifest(path)["short_by_chars"]
                    and not _unretried(_manifest(path))):
                return path
            return extra.hplt_sample(src.sample["lang_codes"][lang], folder, max_chars=max_chars, seed=seed)
        if fetch == "indian_english":
            path = folder / f"{src.id}.en.parquet"
            exclude = extra.e5_english_ids(E5_SLICES, E5_SPARE_IDS)
            cpt = extra.INDIAN_ENGLISH_CHARS_PER_TOKEN
            wanted = {"seed": extra.INDIAN_ENGLISH_SEED, "revision": extra.FINEWEB["revision"],
                      "max_bytes": extra.INDIAN_ENGLISH_MAX_BYTES, "chars_per_token": cpt,
                      "exclude_ids_sha256": extra.ids_sha256(exclude)}
            # kept even if short: drawing it again reads gigabytes of FineWeb and stops at the same place
            if _cached(path, wanted, "tokens_wanted", {round(size / cpt) for size in redraws}):
                return path
            return extra.indian_english_docs(folder, exclude_ids=exclude, tokens=round(max_chars / cpt))
        path = folder / f"{stem}.parquet"
        wanted = {"seed": seed, "revision": src.sample["revision"]}
        if fetch == "hf_files":
            wanted |= {"files_wanted": src.sample["files"], "data_files": src.sample["data_files"]}
        else:
            wanted["shuffle_buffer"] = src.sample.get("shuffle_buffer", SHUFFLE_BUFFER)
        if _cached(path, wanted, "max_chars", set(redraws)):
            return path
        if fetch == "hf_files":
            return extra.hf_file_subset(src, folder, files=src.sample["files"], lang=lang, max_chars=max_chars,
                                        seed=seed)
        return sample_source(src, folder, lang=lang, max_chars=max_chars, seed=seed)

    def draw(lang: str | None, max_chars: int) -> Draw:
        if fetch == "pmindia":  # whole files: nothing to cap
            url = src.sample["data_files"].replace("{lang}", src.sample["lang_codes"][lang])
            tsv, record = extra.pmindia_download(url, folder / "pmindia")
            return Draw([(doc_id, text, lang) for doc_id, text in extra.pmindia_documents(tsv, lang)], False, 0, record)
        path = sampled(lang, max_chars)
        manifest = _manifest(path)
        record = {key: manifest[key] for key in _RECORD_KEYS if key in manifest}
        short = manifest.get("short_by_chars", 0)  # a file that another made up is recorded, not short
        capped = short == 0 if fetch in ("hplt", "indian_english") else manifest["capped"]
        return Draw(_read(path, lang if lang is not None else only), capped, short, record)

    return draw


# ----------------------------------------------------------------------------------------------------------- screening


def _no_counts() -> Counter:
    return Counter(exact=0, contained=0, fragment=0, duplicate=0)


def _eval_text(counts: Counter) -> int:
    """How many of the screened-out documents held, or were, eval text."""
    return counts["exact"] + counts["contained"] + counts["fragment"]


def screens_near_duplicates(arm: dict) -> bool:
    """Whether the arm's pool keeps one of each pair of near duplicates: Wikipedia, and any arm whose ``reason`` in the
    arm table promises it."""
    return arm["source"] == "wikipedia" or "near duplicates" in " ".join(arm["reason"].split()).lower()


class EvalScreen:
    """The eval documents, indexed once, to screen train documents against."""

    def __init__(self, eval_texts: Iterable[str]):
        by_hash = {pools.text_hash(text): text for text in eval_texts}
        self.hashes = set(by_hash)
        self.index = pools.ContainmentIndex(by_hash)

    def screen(self, items: Iterable[tuple], seen: set[str], counts: Counter) -> list[tuple]:
        """The items, ``(doc_id, text, ...)``, that are not eval text and not in ``seen`` (hashes of those kept
        before, which the kept ones join); ``counts`` gets what was dropped, each document once: ``exact`` (an eval
        text), ``duplicate`` (in ``seen``), ``contained`` (holds an eval document) or ``fragment`` (lies in one)."""
        kept = []
        for item in items:
            key = pools.text_hash(item[1])
            if key in self.hashes:
                counts["exact"] += 1
            elif key in seen:
                counts["duplicate"] += 1
            else:
                held, holding = self.index.overlap(item[1])
                if held:
                    counts["contained"] += 1
                elif holding:
                    counts["fragment"] += 1
                else:
                    seen.add(key)
                    kept.append(item)
        return kept


def screen_against_eval(docs: dict[str, str], eval_texts: Iterable[str]) -> tuple[dict[str, str], dict]:
    """``docs`` (doc_id -> text) without those that have an eval document's ``text_hash``, that hold at least half of
    one's distinct 8-word shingles, that have at least half of their own in one, or that repeat an earlier one of
    ``docs``; and the counts of each."""
    counts = _no_counts()
    kept = EvalScreen(eval_texts).screen(docs.items(), set(), counts)
    return dict(kept), dict(counts)


def page_window(text: str, doc_id: str, *, limit: int = PAGE_WINDOW_CHARS, seed: int = SEED) -> str:
    """At most ``limit`` characters of ``text``: whole pages (cut at its ``<!-- page: N -->`` anchors, which are left
    out) that follow one another from a page drawn by ``seed`` and ``doc_id``, so that the window is not always the
    start. A text that fits is kept whole; a page over the limit is cut at its last space within it.
    """
    pages = [page for page in (part.strip() for part in _PAGE.split(text)) if page]
    if not pages:
        return ""
    last, rest = len(pages) - 1, len(pages[-1])
    while last and rest + 1 + len(pages[last - 1]) <= limit:  # no later start leaves a full window
        last -= 1
        rest += 1 + len(pages[last])
    start = random.Random(f"{seed}:{doc_id}").randrange(last + 1)
    window = pages[start]
    for page in pages[start + 1 :]:
        if len(window) + 1 + len(page) > limit:
            break
        window += "\n" + page
    if len(window) > limit:
        window = window[: limit + 1].rsplit(maxsplit=1)[0][:limit]
    return window


def declared_scripts(arm: dict) -> set[str]:
    """The scripts the arm declares: those of its languages, and Latin for aligned pairs, which hold their English."""
    return {SCRIPT_OF[lang] for lang in arm["languages"]} | ({"Latin"} if arm["split"] == "pairs" else set())


def _unknown_and_visible(text: str) -> tuple[int, int]:
    return len(_UNKNOWN.findall(text)), len(text) - len(_UNSEEN.findall(text))


def unknown_share(text: str) -> float:
    """The share of the visible characters (no spaces, controls or format characters) that are Private Use, unassigned
    or otherwise of no script."""
    unknown, visible = _unknown_and_visible(text)
    return unknown / visible if visible else 0.0


def stopword_share(text: str) -> float:
    """The share of the words that are in ``STOPWORDS``; 0 for a text without words."""
    found = words(text)
    return sum(word in STOPWORDS for word in found) / len(found) if found else 0.0


def garbled(text: str) -> bool:
    return unknown_share(text) > MAX_UNKNOWN_SHARE or stopword_share(text) < MIN_STOPWORD_SHARE


# -------------------------------------------------------------------------------------------------------------- an arm


def _token_counts(docs: list[Doc], tokenizer) -> list[int]:
    """The tokens of each document, EOS included."""
    counts = []
    for batch in batched(docs, 1_000):
        counts += [len(e.ids) + 1 for e in tokenizer.encode_batch_fast([d[1] for d in batch], add_special_tokens=False)]
    return counts


def control_exclusions(b0_root: Path, b0_pools: Path, tokenizer: Path,
                       e5_slices: Path = E5_SLICES) -> dict[str, tuple[set[str], set[str]]]:
    """What the control arm may not draw: name -> (doc ids, text hashes). ``b0_train`` is every document of B0's train
    shards, which must be those of its ``pools.json``; ``e5_held_out`` the FineWeb-2 documents of E5's slices."""
    frozen = json.loads(Path(b0_pools).read_text(encoding="utf-8"))
    train = discover_shards(Path(b0_root) / "shards", "train", pools._file_sha256(tokenizer))
    if shard_set_sha256(train) != frozen["shard_set_sha256"]["train"]:
        raise ValueError(f"{b0_root}: the train shards are not those of {b0_pools}")
    ids: set[str] = set()
    for shard in train:
        ids.update(pq.read_table(shard.stem.with_name(f"{shard.stem.name}.docs.parquet"),
                                 columns=["doc_id"])["doc_id"].to_pylist())
    held_out: set[str] = set()
    for pattern in E5_HELD_OUT:
        if not (files := sorted(Path(e5_slices).glob(pattern))):
            raise FileNotFoundError(f"{e5_slices}: no {pattern}: E5's held-out documents (experiments/E5/run.sh)")
        for path in files:
            held_out.update(map(pools.text_hash, pq.read_table(path, columns=["text"])["text"].to_pylist()))
    return {"b0_train": (ids, pools.shard_hashes(train, tokenizer)), "e5_held_out": (set(), held_out)}


def _prepare(arm: dict, lang: str | None, drawn: Draw, screen: EvalScreen, seen: set[str], near: NearDupIndex | None,
             counts: Counter, page_limit: int | None, seed: int,
             excluded: Mapping[str, tuple[set[str], set[str]]]) -> list[Doc]:
    """A draw screened, cut to page windows where the source has them, without the near duplicates of a document of
    ``near`` (of this or an earlier draw of the arm), and shuffled. An arm of ``SCRIPT_FILTER`` loses the documents not
    in its declared script first, and one of ``GARBLE_FILTER`` then its garbled ones. The documents of ``excluded``
    (``control_exclusions``) go before all of these."""
    docs = [(doc_id, unicodedata.normalize("NFC", text), of) for doc_id, text, of in drawn.docs if text.strip()]
    for name, (ids, hashes) in excluded.items():
        kept = [doc for doc in docs if doc[0] not in ids and pools.text_hash(doc[1]) not in hashes]
        counts[name] += len(docs) - len(kept)
        docs = kept
    if (minimum := SCRIPT_FILTER.get(arm["source"])) is not None:
        scripts = declared_scripts(arm)
        in_script = [doc for doc in docs
                     if math.fsum(share for name, share in script_profile(doc[1]).items() if name in scripts) >= minimum]
        counts["wrong_script"] += len(docs) - len(in_script)
        docs = in_script
    if arm["source"] in GARBLE_FILTER:
        readable = [doc for doc in docs if not garbled(doc[1])]
        counts["garbled"] += len(docs) - len(readable)
        docs = readable
    if page_limit is None:
        docs = screen.screen(docs, seen, counts)
    else:
        docs = screen.screen(docs, set(), counts)  # whole documents, before any is cut
        windows = ((page_window(text, doc_id, limit=page_limit, seed=seed), of) for doc_id, text, of in docs)
        docs = screen.screen([(pools._doc_id(arm["source"], text), text, of) for text, of in windows if text], seen,
                             counts)
    if near is not None:
        distinct = [doc for doc in docs if near.add(doc[1]) is None]
        counts["near_duplicate"] += len(docs) - len(distinct)
        docs = distinct
    random.Random(f"{seed}:{arm['id']}:{lang}").shuffle(docs)
    return docs


def build_arm(arm: dict, out: Path, tokenizer: Path, eval_texts: list[str], *,
              draw: Callable[[str | None, int], Draw] | None = None, shares: Mapping[str, float] | None = None,
              run_tokens: int = RUN_TOKENS, page_limit: int | None = PAGE_WINDOW_CHARS, seed: int = SEED,
              registry: Path = REGISTRY,
              excluded: Mapping[str, tuple[set[str], set[str]]] | None = None) -> list[ShardInfo]:
    """Sample, screen and write the arm's train shards under ``<out>/shards/train``, and its record at
    ``<out>/records/<id>.json``; return the shards, none for a ``supply_limited`` arm. The arm's earlier shards and
    record are removed first, so a build that fails leaves neither. The control arm needs ``excluded``
    (``control_exclusions``).
    """
    control = arm.get("role") == CONTROL_ROLE
    if control and excluded is None:
        raise ValueError(f"{arm['id']}: the control arm is built only with its exclusions (control_exclusions)")
    excluded = excluded or {}
    out, started = Path(out), time.monotonic()
    record_path, train = out / "records" / f"{arm['id']}.json", out / "shards" / "train"
    record_path.unlink(missing_ok=True)
    for stale in train.glob(f"{pack_prefix(arm)}.*"):
        stale.unlink()
    if draw is None:
        source = {s.id: s for s in load_registry(registry)}[arm["source"]]
        draw = drawer(arm, source, out / "samples", seed=arm.get("seed", seed))
    if arm["split"] == "single":
        shares = {arm["languages"][0]: 1.0}
    elif arm["split"] != "natural" and shares is None:
        shares = pools.indic_shares(E4_MANIFEST)
    page_limit = page_limit if arm["source"] in PAGE_WINDOW_SOURCES else None
    encoder = pools._tokenizer(tokenizer)
    screen = EvalScreen(eval_texts)
    sizes = draw_sizes(arm, shares or {}, run_tokens=run_tokens)

    drawn: dict[str | None, Draw] = {}
    for attempt in range(MAX_REDRAWS + 1):
        for unit, size in sizes.items():
            if unit not in drawn:
                require_free_disk(out)
                drawn[unit] = draw(unit, size)
                print(f"{arm['id']}: drew {len(drawn[unit].docs):,} documents (lang {unit}, max_chars {size:,}), "
                      f"{time.monotonic() - started:.0f} s", flush=True)
        counts, seen = _no_counts(), set()
        filters = {"wrong_script": SCRIPT_FILTER, "garbled": GARBLE_FILTER}
        counts = Counter({name: 0 for name, sources in filters.items() if arm["source"] in sources}
                         | dict.fromkeys(excluded, 0) | dict(counts))
        near = NearDupIndex() if screens_near_duplicates(arm) else None
        if near is not None:
            counts["near_duplicate"] = 0
        by_lang: dict[str, list[Doc]] = {lang: [] for lang in arm["languages"]}
        tokens: dict[str, int] = dict.fromkeys(arm["languages"], 0)
        for unit in sizes:
            docs = _prepare(arm, unit, drawn[unit], screen, seen, near, counts, page_limit, seed, excluded)
            for doc, count in zip(docs, _token_counts(docs, encoder), strict=True):
                by_lang[doc[2]].append(doc)
                tokens[doc[2]] += count
        if arm["split"] == "natural":
            total = sum(tokens.values())
            shares = {lang: count / total for lang, count in tokens.items() if count} if total else {}
        targets, mix_shares, short = redistribute(arm, shares, tokens, run_tokens=run_tokens)
        # a language short only because max_chars cut its sample is not short. In one draw of all the source the
        # shares are its own, so only an arm with no language left is short of characters
        again = [unit for unit in sizes if drawn[unit].capped and (unit in short if unit is not None else not targets)]
        if not again:
            break
        if attempt == MAX_REDRAWS:
            raise RuntimeError(f"{arm['id']}: the samples of {again} are still cut at max_chars after "
                               f"{MAX_REDRAWS} draws again; check CHARS_PER_TOKEN")
        for unit in again:
            sizes[unit] *= 2
            del drawn[unit]

    unanchored = None
    if page_limit is not None:
        texts = [text for d in drawn.values() for _, text, _ in d.docs]
        unanchored = sum(not _PAGE.search(text) for text in texts)
        if unanchored == len(texts):
            raise ValueError(f"{arm['id']}: no document has a page anchor ({_PAGE.pattern}): the windows would all be "
                             f"document starts; nothing was written")
    short_by_chars = sum(d.short_by_chars for d in drawn.values())
    if short_by_chars and targets:
        advice = ""
        if arm["fetch"] == "indian_english":  # its short sample is kept, so the same settings are refused again
            advice = ("; raise INDIAN_ENGLISH_MAX_BYTES (bda.fetch.extra) if max_bytes stopped it, or change the draw's "
                      "settings: the kept sample is keyed on them and is then drawn again by itself")
        raise ValueError(f"{arm['id']}: the fetch came up short (short_by_chars {short_by_chars:,}) and the arm is not "
                         f"supply_limited: a source that ran out or a cut stream; nothing was written{advice}")
    shards, rows = [], []
    for lang, need in targets.items():
        pack = pack_name(arm, lang)
        chosen = list(pools.until_tokens(((doc_id, text) for doc_id, text, _ in by_lang[lang]), encoder, need, pack))
        words = sum(len(text.split()) for _, text in chosen)
        unit = lang if lang in drawn else None
        sources = [{"source": arm["source"], "licence": arm["licence"], "research_only": False,
                    "status": arm["status"], "need_tokens": need, **drawn[unit].record}]
        info = write_shard(chosen, tokenizer, train / pack, pack_id=pack, lane=arm["lane"], split="train",
                           source_id=arm["source"], lang=lang, sources=sources)
        shards.append(info)
        rows.append({"split": "train", "name": pack, "lane": arm["lane"], "tokens": info.token_count,
                     "docs": info.doc_count, "bytes": (train / f"{pack}.bin").stat().st_size,
                     "manifest_sha256": info.manifest_sha256, "path": f"shards/train/{pack}",
                     "licence": arm["licence"], "research_only": False, "status": arm["status"], "sources": sources,
                     "need_tokens": need, "words": words})
        print(f"{arm['id']}: {pack}: {info.doc_count:,} documents, {info.token_count:,} tokens (target {need:,})",
              flush=True)

    leaked = _no_counts()
    screen.screen(((None, text) for text in pools.shard_texts(shards, tokenizer)), set(), leaked)
    if _eval_text(leaked):
        for stale in train.glob(f"{pack_prefix(arm)}.*"):
            stale.unlink()
        raise RuntimeError(f"{arm['id']}: the built shards hold eval text: {dict(leaked)}; they were removed")
    record = {
        "id": arm["id"], "source": arm["source"], "lane": arm["lane"], "split": arm["split"],
        "licence": arm["licence"], "status": "built" if targets else "supply_limited", "atlas_status": arm["status"],
        "tokenizer_sha256": pools._file_sha256(tokenizer), "need_tokens": arm_need(run_tokens),
        "available_tokens": sum(tokens.values()), "tokens": sum(row["tokens"] for row in rows),
        "docs": sum(row["docs"] for row in rows), "words": sum(row["words"] for row in rows),
        "shares": {pack_name(arm, lang): share for lang, share in mix_shares.items()},
        "short_languages": short, "short_by_chars": short_by_chars, "screening": dict(counts),
        "sampled_docs": sum(len(d.docs) for d in drawn.values()), "eval_intersection": 0, "rows": rows,
    }
    if control:
        record["role"] = CONTROL_ROLE
    if unanchored is not None:
        record["docs_without_page_anchors"] = unanchored
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{arm['id']}: {record['status']}, {record['tokens']:,} tokens (need {record['need_tokens']:,}, available "
          f"{record['available_tokens']:,}), short {short}, screened out {dict(counts)}, "
          f"{time.monotonic() - started:.0f} s", flush=True)
    return shards


# ------------------------------------------------------------------------------------------------------ mix and summary


def write_mix(arm: dict, packs: Mapping[str, float], out: Path, *, b0_mix: Path = B0_MIX) -> Path:
    """Write ``<out>/E6-<source>.yaml``: B0's lanes times 0.9 and the arm's lane at 0.10, B0's pack weights as they
    are and ``packs``, the arm's pack shares."""
    b0 = yaml.safe_load(Path(b0_mix).read_text(encoding="utf-8"))
    mix = {
        "name": arm["id"],
        "lanes": {lane: round(weight * (1 - ARM_FRACTION), 6) for lane, weight in b0["lanes"].items()}
                 | {arm["lane"]: ARM_FRACTION},
        "exact_lane": b0["exact_lane"],
        "packs": {**b0["packs"], arm["lane"]: dict(packs)},
    }
    path = Path(out) / f"{arm['id']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# E6 arm {arm['id']}: B0's mix with every lane x 0.9 and 10% {arm['source']}. Written by\n"
            f"# bda.proxy.arm_pools (experiments/E6/run_pools.sh); not edited by hand.\n")
    path.write_text(head + yaml.safe_dump(mix, sort_keys=False), encoding="utf-8")
    return path


def mix_of_record(arm: dict, record: dict, out: Path, *, b0_mix: Path = B0_MIX) -> Path | None:
    """The arm's mix from its record: written for a built arm; for a ``supply_limited`` one removed and None."""
    if record["status"] == "built":
        return write_mix(arm, record["shares"], out, b0_mix=b0_mix)
    (Path(out) / f"{arm['id']}.yaml").unlink(missing_ok=True)
    return None


def _output(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def e6_summary(b0_pools: Path, arms: list[dict], out: Path) -> dict:
    """Write the E6 ``pools.json`` to ``out`` and return it: B0's shard entries as they are, then every built arm's,
    from the arms' records. The eval set is B0's."""
    b0 = json.loads(Path(b0_pools).read_text(encoding="utf-8"))
    sha = b0["setup"]["tokenizer_sha256"]
    if other := sorted(record["id"] for record in arms if record["tokenizer_sha256"] != sha):
        raise ValueError(f"these arms were built with another tokenizer than B0's: {other}")
    shards = [*b0["shards"], *(row for record in arms for row in record["rows"])]
    for split in ("train", "eval"):
        names = Counter(row["name"] for row in shards if row["split"] == split)
        if twice := sorted(name for name, count in names.items() if count > 1):
            raise ValueError(f"two {split} shards of one name: {twice}")
    lanes: Counter = Counter()
    for row in shards:
        if row["split"] == "train":
            lanes[row["lane"]] += row["tokens"]
    sets = {split: shard_set_sha256([SimpleNamespace(stem=Path(row["name"]), manifest_sha256=row["manifest_sha256"])
                                     for row in shards if row["split"] == split])
            for split in ("train", "eval")}
    if sets["eval"] != b0["shard_set_sha256"]["eval"]:
        raise ValueError("the eval set is not B0's")
    summary = {
        "setup": {
            "what": "E6 train pools: B0's shards and one pool an arm, with B0's eval slices, as bda-shard-v1",
            "data": "B0's pools.json entries and new samples of the arms' sources; revisions and sha256s per shard "
                    "under sources", "tokenizer_sha256": sha, "seed": SEED, "arm_fraction": ARM_FRACTION,
            "pool_margin": POOL_MARGIN, "run_tokens": RUN_TOKENS,
            "hardware": _output(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine(),
            "date": datetime.now(UTC).date().isoformat(), "run": "experiments/E6/run_pools.sh", "tag": "measured",
        },
        "train_eval_intersection": b0["train_eval_intersection"] + sum(r["eval_intersection"] for r in arms),
        "train_tokens_by_lane": dict(lanes),
        "indic_shares": b0["indic_shares"],
        "arms": [{key: value for key, value in record.items() if key != "rows"} for record in arms],
        "shard_set_sha256": sets,
        "shards": shards,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def copy_b0(b0_root: Path, b0_pools: Path, out: Path) -> None:
    """Copy B0's train and eval shards, which must be those its ``pools.json`` lists, into ``<out>/shards``."""
    b0 = json.loads(Path(b0_pools).read_text(encoding="utf-8"))
    sha = b0["setup"]["tokenizer_sha256"]
    for split in ("train", "eval"):
        found = discover_shards(Path(b0_root) / "shards", split, sha)
        if shard_set_sha256(found) != b0["shard_set_sha256"][split]:
            raise ValueError(f"{b0_root}: the {split} shards are not those of {b0_pools}")
        target = Path(out) / "shards" / split
        require_free_disk(out)
        target.mkdir(parents=True, exist_ok=True)
        for info in found:
            for suffix in SHARD_SUFFIXES:
                name = info.stem.name + suffix
                shutil.copyfile(info.stem.with_name(name), target / name)


def check(out: Path, results: Path, tokenizer: Path, mixes: list[Path]) -> int:
    """Read every shard under ``out`` back against ``results`` and the mixes (``kaggle.verify_inputs``), then decode
    them: no train document with an eval document's text, and no arm document that holds half of one or has half of its
    own shingles in one, and no control document with the text of one of B0's train documents. B0's shards, built and
    frozen before, are compared by text only. 0 if so."""
    inputs = load_inputs(out, pools=results, tokenizer=tokenizer)
    checked = verify_inputs(inputs, mixes)
    sha = checked["tokenizer_sha256"]
    summary = json.loads(Path(results).read_text(encoding="utf-8"))
    arm_lanes = {arm["lane"] for arm in summary["arms"]}
    evals = list(pools.shard_texts(discover_shards(inputs.shards, "eval", sha), tokenizer))
    screen = EvalScreen(evals)
    train = discover_shards(inputs.shards, "train", sha)
    frozen = pools.shard_hashes([s for s in train if s.lane not in arm_lanes], tokenizer)
    shared = frozen & screen.hashes
    control_lanes = {arm["lane"] for arm in summary["arms"] if arm.get("role") == CONTROL_ROLE}
    in_b0 = sum(pools.text_hash(text) in frozen
                for text in pools.shard_texts([s for s in train if s.lane in control_lanes], tokenizer))
    found = _no_counts()
    arm_texts = pools.shard_texts([s for s in train if s.lane in arm_lanes], tokenizer)
    screen.screen(((None, text) for text in arm_texts), set(), found)
    found["exact"] += len(shared)
    print(f"checked {checked['train_shards']} train and {checked['eval_shards']} eval shards and {len(mixes)} mixes; "
          f"train documents with eval text: {found['exact']} exact, {found['contained']} contained, "
          f"{found['fragment']} fragments")
    if control_lanes:
        print(f"control train documents that B0 trains on: {in_b0}")
    return int(bool(_eval_text(found) or in_b0))


def pack_scripts(shard: ShardInfo, tokenizer: Path, *, declared: set[str] | None = None) -> dict:
    """What script a pack is in, from its decoded documents: the letters by script (``counts``) and the shares of the
    largest three (``letters``), and the
    documents (and their share of characters) with less than half their letters in the script of the pack's language
    (``<source>.<lang>``, or English). Aligned pairs (PMIndia) are about half English, so theirs sit near the line.
    Also the code points of no script (``unknown``, of ``visible`` characters) and, with ``declared`` scripts, the
    documents with under 0.95 of their letters in them (``docs_off_declared``).
    """
    name = shard.stem.name
    expected = SCRIPT_OF[name.rsplit(".", 1)[1] if "." in name else "en"]
    letters: Counter = Counter()
    docs = under = chars = under_chars = unknown = visible = off = 0
    for text in pools.shard_texts([shard], tokenizer):
        counts = script_counts(text)
        letters.update(counts)
        of_text = _unknown_and_visible(text)
        unknown, visible = unknown + of_text[0], visible + of_text[1]
        if declared is not None and sum(counts.values()):
            off += sum(counts[script] for script in declared) < 0.95 * sum(counts.values())
        docs += 1
        chars += len(text)
        if counts[expected] < sum(counts.values()) / 2:
            under += 1
            under_chars += len(text)
    total = sum(letters.values()) or 1
    return {"expected": expected, "counts": letters,
            "letters": {script: count / total for script, count in letters.most_common(3)},
            "docs": docs, "docs_under_half": under, "chars_under_half": under_chars / chars if chars else 0.0,
            "unknown": unknown, "visible": visible, "docs_off_declared": off}


def declared_share(counts: Iterable[Counter], scripts: set[str]) -> float:
    """The share of the letters of ``counts`` (one Counter a pack) that are in ``scripts``."""
    total: Counter = sum(counts, Counter())
    return sum(total[script] for script in scripts) / (sum(total.values()) or 1)


# ------------------------------------------------------------------------------------------------------------- the run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bda.proxy.arm_pools", description=__doc__.split("\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--list", action="store_true", help="the ids of the included arms")
    what.add_argument("--arm", help="build the pools and the mix of one arm")
    what.add_argument("--summary", action="store_true", help="copy B0's shards and write the E6 pools.json")
    what.add_argument("--check", action="store_true", help="read the shards back and check train against eval")
    what.add_argument("--scripts", action="store_true",
                      help="print each arm pack's letters by script, and each arm's share in its declared scripts")
    parser.add_argument("--arms", type=Path, default=ARMS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--b0", type=Path, default=B0_ROOT, help="the folder of B0's shards")
    parser.add_argument("--e5", type=Path, default=E5_SLICES, help="E5's slices, which the control arm leaves out")
    parser.add_argument("--mix-dir", type=Path, default=MIX_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--tokenizer", type=Path, help="default: the proxy tokenizer of E4b's record")
    args = parser.parse_args(argv)
    arms = {arm["id"]: arm for arm in load_arms(args.arms)}
    if args.list:
        print("\n".join(arms))
        return 0
    tokenizer = args.tokenizer or load_proxy_tokenizer()[0]
    if args.arm:
        if args.arm not in arms:
            parser.error(f"{args.arm!r} is not an included arm of {args.arms}")
        b0 = json.loads(B0_POOLS.read_text(encoding="utf-8"))
        evals = discover_shards(args.b0 / "shards", "eval", pools._file_sha256(tokenizer))
        if shard_set_sha256(evals) != b0["shard_set_sha256"]["eval"]:
            raise SystemExit(f"{args.b0}: the eval shards are not those of {B0_POOLS}")
        excluded = (control_exclusions(args.b0, B0_POOLS, tokenizer, args.e5)
                    if arms[args.arm].get("role") == CONTROL_ROLE else None)
        build_arm(arms[args.arm], args.out, tokenizer, list(pools.shard_texts(evals, tokenizer)), excluded=excluded)
        record = json.loads((args.out / "records" / f"{args.arm}.json").read_text(encoding="utf-8"))
        mix_of_record(arms[args.arm], record, args.mix_dir)
        return 0
    if args.scripts:
        shards = discover_shards(args.out / "shards", "train", pools._file_sha256(tokenizer))
        for arm in arms.values():
            counts, totals = [], Counter()
            declared = declared_scripts(arm)
            for shard in (s for s in shards if s.lane == arm["lane"]):
                found = pack_scripts(shard, tokenizer, declared=declared)
                counts.append(found["counts"])
                totals.update({key: found[key] for key in ("unknown", "visible", "docs", "docs_off_declared")})
                letters = ", ".join(f"{script} {share:.3f}" for script, share in found["letters"].items())
                print(f"{shard.stem.name}: {letters}; under half {found['expected']}: {found['docs_under_half']:,} of "
                      f"{found['docs']:,} documents, {found['chars_under_half']:.3f} of the characters")
            if counts:
                print(f"== {arm['id']}: {declared_share(counts, declared):.4f} of the letters in the declared "
                      f"{', '.join(sorted(declared))}; {totals['docs_off_declared']:,} of {totals['docs']:,} documents "
                      f"under 0.95; unknown code points {totals['unknown'] / max(totals['visible'], 1):.6f} of the "
                      f"visible characters")
        return 0
    mixes = sorted(args.mix_dir.glob("E6-*.yaml"))
    if args.summary:
        paths = {name: args.out / "records" / f"{name}.json" for name in arms}
        if missing := [name for name, path in paths.items() if not path.is_file()]:
            raise SystemExit(f"these arms are not built: {missing}")
        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths.values()]
        copy_b0(args.b0, B0_POOLS, args.out)
        summary = e6_summary(B0_POOLS, records, args.results)
        built = sum(record["status"] == "built" for record in records)
        print(f"{built} arms built, {len(records) - built} supply_limited; {len(summary['shards'])} shards; wrote "
              f"{args.results}")
        return 0
    return check(args.out, args.results, tokenizer, mixes)


if __name__ == "__main__":
    sys.exit(main())
