"""One BPE per script, combined into one tokenizer under a merge budget for each script.

Every document is cut into the pieces of ``train_bpe.SPLIT_PATTERN`` (no token ever crosses two pieces), and each
piece goes into the bucket of its script. ``train_buckets`` trains a BPE on every bucket alone, and ``combine``
interleaves the buckets' merge lists::

    key(bucket b, i-th new token of b, i = 1, 2, ...) = (i / budgets[b], BUCKETS.index(b))

The merges are taken in ascending key order, each bucket's own order kept. A merge whose token is there already is
skipped and counts for nobody. So a cut of the combined tokenizer gives every bucket the same share of its budget:
``truncate(combine(B, V), v)`` has the merges of ``combine(B, v)``.
"""
import hashlib
import heapq
import json
import multiprocessing
import warnings
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import regex
from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers

from bda.tokenizer.corpus import MANIFEST, NEWLINE, read_corpus
from bda.tokenizer.train_bpe import SPECIALS, SPLIT_PATTERN, save, train_raw

# The scripts with a bucket of their own, then every other script, then the pieces of no script.
BUCKETS: tuple[str, ...] = ("Latin", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu",
                            "Kannada", "Malayalam", "Arabic", "other", "common")

_SCRIPTED = regex.compile(r"[^\p{Script=Common}\p{Script=Inherited}\p{Script=Unknown}]")
_NAMED_SCRIPT = regex.compile("|".join(rf"(?P<{name}>\p{{Script={name}}})" for name in BUCKETS[:-2]))
_NFC = normalizers.NFC()
_SPLIT = pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated")
_BATCH_CHARS = 1_000_000  # the text one worker splits at a time


def piece_bucket(piece: str) -> str:
    """The bucket of ``piece``: the script of its first character that is not Common, Inherited or Unknown."""
    first = _SCRIPTED.search(piece)
    if first is None:
        return "common"
    named = _NAMED_SCRIPT.match(first.group())
    return named.lastgroup if named else "other"


def split_pieces(text: str) -> list[str]:
    """The pieces the tokenizer's pre-tokenizer makes of ``text``, after NFC."""
    return [piece for piece, _ in _SPLIT.pre_tokenize_str(_NFC.normalize_str(text))]


def _split_batch(documents: list[str]) -> dict[str, tuple[int, str]]:
    """For each bucket the documents have pieces of: how many, and their lines."""
    lines: dict[str, list[str]] = {}
    for document in documents:
        for piece in split_pieces(document):
            lines.setdefault(piece_bucket(piece), []).append(piece.replace("\n", NEWLINE))
    return {bucket: (len(found), "\n".join(found) + "\n") for bucket, found in lines.items()}


def _batches(documents: Iterable[str]) -> Iterator[list[str]]:
    batch, chars = [], 0
    for document in documents:
        batch.append(document)
        chars += len(document)
        if chars >= _BATCH_CHARS:
            yield batch
            batch, chars = [], 0
    if batch:
        yield batch


def _split_all(corpus_dir: Path, workers: int) -> Iterator[dict[str, tuple[int, str]]]:
    """``_split_batch`` of the whole corpus, in order, with no more than a few batches in memory."""
    batches = _batches(read_corpus(corpus_dir))
    if workers <= 1:
        yield from map(_split_batch, batches)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_split_batch, batch))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _write_json(path: Path, data: dict) -> None:
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def split_corpus(corpus_dir: Path, out_dir: Path, *, workers: int = 8) -> dict[str, int]:
    """Write every piece of the corpus in ``corpus_dir`` to its bucket, and return the pieces per bucket.

    Each bucket is a corpus of its own, ``out_dir/<bucket>/``, that ``read_corpus`` reads one piece at a time: joined
    back into text, a bucket's pieces would fuse words whose separator went to another bucket. A bucket with no pieces
    gets an empty file. The manifests are written last, so a stopped run leaves no corpus that looks whole.
    """
    out_dir = Path(out_dir)
    parts = {bucket: out_dir / bucket / f"{bucket}.txt.tmp" for bucket in BUCKETS}
    for part in parts.values():
        part.parent.mkdir(parents=True, exist_ok=True)
        (part.parent / MANIFEST).unlink(missing_ok=True)
    counts = dict.fromkeys(BUCKETS, 0)
    files = {bucket: part.open("w", encoding="utf-8", newline="\n") for bucket, part in parts.items()}
    try:
        for found in _split_all(Path(corpus_dir), workers):
            for bucket, (count, lines) in found.items():
                counts[bucket] += count
                files[bucket].write(lines)
    finally:
        for file in files.values():
            file.close()
    for bucket, part in parts.items():
        part.replace(part.with_suffix(""))
        _write_json(part.parent / MANIFEST, {"parts": {bucket: {"pieces": counts[bucket]}}})
    return counts


def train_buckets(bucket_dir: Path, depths: dict[str, int], out_dir: Path, *,
                  min_frequency: int = 2) -> dict[str, Path]:
    """Train each bucket of ``depths`` alone, to that many tokens beyond the 256 bytes, into ``out_dir/<bucket>.json``.

    A bucket with no more pairs that reach ``min_frequency`` ends with fewer. Beside each tokenizer,
    ``<bucket>.meta.json`` records what it was trained with and the tokenizer's sha256, which ``combine`` checks. An
    older sidecar is removed before the training starts, so a stopped run leaves none to vouch for anything.
    """
    _check_buckets(depths)
    done = {}
    for bucket in (bucket for bucket in BUCKETS if bucket in depths):
        path = Path(out_dir) / f"{bucket}.json"
        _sidecar(path).unlink(missing_ok=True)
        tokenizer = train_raw(read_corpus(Path(bucket_dir) / bucket), 256 + depths[bucket], min_frequency)
        done[bucket] = save(tokenizer, path)
        _write_sidecar(path, depths[bucket], min_frequency)
    return done


def _sidecar(tokenizer: Path) -> Path:
    return Path(tokenizer).with_suffix(".meta.json")


def _config_sha256(data: dict) -> str:
    """Of how a tokenizer's JSON normalises and splits text."""
    config = {"normalizer": data["normalizer"], "pre_tokenizer": data["pre_tokenizer"]}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _write_sidecar(tokenizer: Path, depth: int, min_frequency: int) -> None:
    data = json.loads(Path(tokenizer).read_text(encoding="utf-8"))
    _write_json(_sidecar(tokenizer), {"depth": depth, "min_frequency": min_frequency,
                                      "merges": len(data["model"]["merges"]), "config_sha256": _config_sha256(data),
                                      "tokenizer_sha256": _file_sha256(tokenizer)})


def _read_sidecar(tokenizer: Path, data: dict) -> dict:
    """The sidecar of the bucket tokenizer whose JSON is ``data``, which must be the one it was written for."""
    path = _sidecar(tokenizer)
    if not path.exists():
        raise ValueError(f"{path}: missing; train the bucket with train_buckets")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta["merges"] != len(data["model"]["merges"]) or meta["config_sha256"] != _config_sha256(data)
            or meta.get("tokenizer_sha256") != _file_sha256(tokenizer)):
        raise ValueError(f"{path}: does not match {Path(tokenizer).name}; train the bucket again")
    return meta


def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_buckets(names: Iterable[str]) -> None:
    unknown = sorted(set(names) - set(BUCKETS))
    if unknown:
        raise ValueError(f"not buckets: {', '.join(unknown)}")


def _read_bucket(path: Path) -> dict:
    """The JSON of a bucket's tokenizer, with its merges as pairs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    if data["added_tokens"] or {t for t, i in vocab.items() if i < 256} != set(pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError(f"{path}: not a bucket tokenizer (256 byte tokens, then merges, no special tokens)")
    # tokenizers writes a merge as a pair, older versions as "left right"
    data["model"]["merges"] = [m.split(" ") if isinstance(m, str) else m for m in data["model"]["merges"]]
    return data


def combine(bucket_tokenizers: dict[str, Path], budgets: dict[str, int], vocab_size: int, out: Path, *,
            depths: dict[str, int], specials: list[str] = SPECIALS) -> Path:
    """Write to ``out`` the tokenizer of ``vocab_size`` tokens that the buckets' budgets give.

    It has the 256 bytes, the merges in the order of the module docstring, and the ``specials`` last. A bucket with no
    budget (or 0) gives nothing. ``depths`` must be what ``train_buckets`` was given, and the buckets must have been
    split and normalised alike and with one ``min_frequency``; their sidecars are checked for all of it. A bucket whose
    list runs out before the size is reached has either run out of pairs (fewer tokens than its depth; the others go
    on) or was not trained deep enough, which is a ``ValueError``. Any refusal leaves no tokenizer and no report at
    ``out``, so that an older one cannot pass for this one (a too-shallow bucket leaves its report).

    ``budget_report.json``, beside ``out``, gives the sha256 of the tokenizer written and for each bucket the tokens ``taken``, the ``duplicates_skipped``
    (merges whose token was there already), of which ``rules_lost`` are pairs the tokenizer does not have, the
    ``merges_read`` from its list, the ``depth_used`` (the tokens those spell) and why the list ran out, if it did.
    A bucket that is too shallow leaves the report, with ``written`` false, and no tokenizer at ``out``.
    """
    out = Path(out)
    out.unlink(missing_ok=True)
    (out.parent / "budget_report.json").unlink(missing_ok=True)
    target = vocab_size - len(specials)
    if target < 256:
        raise ValueError(f"vocab_size {vocab_size}: it must be at least {256 + len(specials)}, "
                         "for 256 bytes and the specials")
    _check_buckets([*bucket_tokenizers, *budgets, *depths])
    if any(budget < 0 for budget in budgets.values()):
        raise ValueError(f"a budget is negative: {budgets}")
    wanted = [bucket for bucket in BUCKETS if budgets.get(bucket, 0) > 0]
    if not wanted:
        raise ValueError("no bucket has a budget")
    missing = [bucket for bucket in wanted if bucket not in bucket_tokenizers or bucket not in depths]
    if missing:
        raise ValueError(f"no tokenizer or no depth for: {', '.join(missing)}")

    lists, template, rows, configs, frequencies = {}, None, {}, {}, {}
    for bucket in (bucket for bucket in BUCKETS if bucket in budgets):
        rows[bucket] = {"budget": budgets[bucket], "depth": depths.get(bucket), "trained": None, "taken": 0,
                        "duplicates_skipped": 0, "rules_lost": 0, "merges_read": 0, "depth_used": 0,
                        "exhausted_naturally": False, "too_shallow": False, "tokenizer_sha256": None}
        if bucket in wanted:
            data = _read_bucket(bucket_tokenizers[bucket])
            meta = _read_sidecar(bucket_tokenizers[bucket], data)
            if meta["depth"] != depths[bucket]:
                raise ValueError(f"{bucket}: trained to depth {meta['depth']}, not {depths[bucket]}")
            configs[bucket] = meta["config_sha256"]
            frequencies[bucket] = meta["min_frequency"]
            rows[bucket]["tokenizer_sha256"] = _file_sha256(bucket_tokenizers[bucket])
            template = template or data
            lists[bucket] = iter(data["model"]["merges"])
            rows[bucket]["trained"] = len(data["model"]["vocab"]) - 256
    if len(set(configs.values())) > 1:
        found = ", ".join(f"{bucket} {sha[:8]}" for bucket, sha in configs.items())
        raise ValueError(f"the buckets are not split and normalised alike (config_sha256): {found}")
    if len(set(frequencies.values())) > 1:
        found = ", ".join(f"{bucket} {value}" for bucket, value in frequencies.items())
        raise ValueError(f"the buckets were trained with different min_frequency: {found}")

    vocab = {t: i for t, i in template["model"]["vocab"].items() if i < 256}
    merges, rules = [], set()
    own = {bucket: set() for bucket in wanted}  # the tokens of each bucket's list read so far
    queue = [(1 / budgets[bucket], BUCKETS.index(bucket), bucket) for bucket in wanted]
    heapq.heapify(queue)
    shallow = None
    while len(vocab) < target and queue and shallow is None:
        _, order, bucket = heapq.heappop(queue)
        row = rows[bucket]
        for left, right in lists[bucket]:
            row["merges_read"] += 1
            token = left + right
            own[bucket].add(token)
            if token in vocab:
                row["duplicates_skipped"] += 1
                row["rules_lost"] += (left, right) not in rules
                continue
            vocab[token] = len(vocab)
            merges.append([left, right])
            rules.add((left, right))
            row["taken"] += 1
            heapq.heappush(queue, ((row["taken"] + 1) / budgets[bucket], order, bucket))
            break
        else:  # the list ran out before the size was reached
            if row["trained"] < depths[bucket]:
                row["exhausted_naturally"] = True
            else:
                row["too_shallow"] = True
                shallow = bucket
    for bucket in wanted:
        rows[bucket]["depth_used"] = len(own[bucket])

    size = len(vocab) + len(specials)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"tokenizer": out.name, "vocab_size": vocab_size, "tokens": size, "written": shallow is None,
              "sha256": None, "buckets": rows}
    if shallow is not None:
        _write_json(out.parent / "budget_report.json", record)
        raise ValueError(f"bucket {shallow} is too shallow: all {rows[shallow]['trained']} tokens of its list are "
                         f"used and the tokenizer has {size} of {vocab_size}; train it deeper than "
                         f"{depths[shallow]}")

    template["model"]["vocab"], template["model"]["merges"] = vocab, merges
    tokenizer = Tokenizer.from_str(json.dumps(template, ensure_ascii=False))
    tokenizer.add_special_tokens(specials)
    if tokenizer.get_vocab_size() < vocab_size:
        warnings.warn(f"{tokenizer.get_vocab_size()} tokens, not {vocab_size}: every bucket ran out of pairs",
                      stacklevel=2)
    save(tokenizer, out)
    record["sha256"] = _file_sha256(out)
    _write_json(out.parent / "budget_report.json", record)
    return out


def interference(combined: Path, bucket_tokenizer: Path, pieces: Iterable[str] | Mapping[str, int]) -> float:
    """The share of a bucket's pieces that ``combined`` does not read as the bucket's own tokenizer does.

    The bucket's tokenizer is cut to the merges ``combine`` took from it (``merges_read`` in the report beside
    ``combined``, so ``combined`` must be the tokenizer that report is of). Tokens are compared as byte strings, since
    the two number them differently. ``pieces`` is a stream of pieces or a mapping of piece to count; only the
    different pieces are held.
    """
    counts = pieces if isinstance(pieces, Mapping) else Counter(pieces)
    total = sum(counts.values())
    if not total:
        raise ValueError("no pieces to compare")
    combined = Path(combined)
    report = combined.parent / "budget_report.json"
    record = json.loads(report.read_text(encoding="utf-8"))
    if not record["written"] or record.get("sha256") != _file_sha256(combined):
        raise ValueError(f"{combined}: not the tokenizer of that report ({report})")
    together = Tokenizer.from_file(str(combined))
    sha = _file_sha256(bucket_tokenizer)
    read = {row["merges_read"] for row in record["buckets"].values() if row["tokenizer_sha256"] == sha}
    if len(read) != 1:
        raise ValueError(f"{bucket_tokenizer}: not a bucket of that combine ({report})")
    data = _read_bucket(bucket_tokenizer)
    data["model"]["merges"] = data["model"]["merges"][:read.pop()]
    alone = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    differ = 0
    for batch in batched(counts, 10_000):
        read = zip(batch, together.encode_batch(list(batch), add_special_tokens=False),
                   alone.encode_batch(list(batch), add_special_tokens=False), strict=True)
        differ += sum(counts[piece] for piece, a, b in read if a.tokens != b.tokens)
    return differ / total
