"""E4b: a merge budget for each script, to lower Urdu and Punjabi parity, and the proxy tokenizer of M4.

E4 trained one BPE on the whole corpus and no size passed its rule, Urdu and Punjabi parity being the reason. Here
each script has a BPE of its own (``budget``) and a budget of the 262,144 tokens. The budgets of the settings are in
``experiments/E4b/settings.yaml``; they start from where E4's own 262,144 tokenizer put its ids (``allocation``).
Every setting is measured as E4 measured (``e4.measure_tokenizer``) and the rule of issue #26 is applied
(``decide_budgets``). The first 65,536 ids of the adopted setting, or of E4 if none is, are the proxy tokenizer that
M4 trains with (``load_proxy_tokenizer``).

The steps, in the order ``experiments/E4b/run.sh`` runs them: ``split`` the corpus and the held-out documents into
buckets, ``allocate`` the budgets, ``train`` each bucket, ``combine`` each setting, ``measure`` them and ``decide``.
Tokenizers and pieces stay under ``data/``; only the tables, the decision and the proxy's record are committed.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import sys
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, chain
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tokenizers import Tokenizer

from bda.figures import budget_parity
from bda.tokenizer import flores
from bda.tokenizer.budget import (
    BUCKETS,
    _batches,
    combine,
    interference,
    piece_bucket,
    split_corpus,
    split_pieces,
    train_buckets,
)
from bda.tokenizer.corpus import _write_json, read_corpus
from bda.tokenizer.e2 import write_csv
from bda.tokenizer.e4 import INDIC, check_against_e3, domain_sets, held_out_parts, measure_tokenizer
from bda.tokenizer.train_bpe import SPECIALS, save, train_raw
from bda.tokenizer.truncate import truncate

PROXY_VOCAB = 65_536
PROXY_RECORD = Path("experiments/E4b/results/proxy_tokenizer.json")
EOT = "<|endoftext|>"
BASELINE = "E4"  # the row of E4's alpha 0.3, 262,144 tokenizer in settings_rows.csv
TARGETS = ("ur", "pa")  # the languages whose parity has to fall
OTHERS = tuple(lang for lang in INDIC if lang not in TARGETS)
CONTROL = "S0"


def thin(items: Iterable, fraction: float) -> Iterator:
    """About ``fraction`` of ``items``, spread evenly over all of them."""
    for number, item in enumerate(items):
        if int((number + 1) * fraction) > int(number * fraction):
            yield item


def _count_batch(documents: list[str]) -> dict[str, Counter]:
    counts = Counter(piece for document in documents for piece in split_pieces(document))
    by_bucket: dict[str, Counter] = {}
    for piece, count in counts.items():
        by_bucket.setdefault(piece_bucket(piece), Counter())[piece] = count
    return by_bucket


def count_pieces(documents: Iterable[str], *, workers: int = 8) -> dict[str, Counter]:
    """How often each piece of ``documents`` occurs, by bucket (every bucket of ``BUCKETS`` has its Counter). Only the
    different pieces are held.
    """
    total = {bucket: Counter() for bucket in BUCKETS}

    def add(found: dict[str, Counter]) -> None:
        for bucket, counts in found.items():
            total[bucket].update(counts)

    batches = _batches(documents)
    if workers <= 1:
        for batch in batches:
            add(_count_batch(batch))
        return total
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_count_batch, batch))
            if len(pending) >= 2 * workers:
                add(pending.popleft().result())
        while pending:
            add(pending.popleft().result())
    return total


def allocation(tokenizer_path: Path, bucket_pieces: Mapping[str, Mapping[str, int] | Iterable[str]]) -> dict[str, int]:
    """Which bucket each id of the tokenizer belongs to, as counts: every id that is neither a byte nor a special
    token goes to the bucket in whose pieces it occurs most (on a tie, the earlier of ``BUCKETS``), and an id that
    occurs in none to ``"unseen"``. A bucket's pieces are a mapping of piece to count, or a stream of pieces.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    names = [bucket for bucket in BUCKETS if bucket in bucket_pieces]
    counts = np.zeros((len(names), size), np.int64)
    for row, bucket in enumerate(names):
        pieces = bucket_pieces[bucket]
        pieces = pieces if isinstance(pieces, Mapping) else Counter(pieces)
        for batch in batched(pieces.items(), 10_000):
            texts, seen = zip(*batch, strict=True)
            encodings = tokenizer.encode_batch_fast(list(texts), add_special_tokens=False)
            ids = np.fromiter(chain.from_iterable(encoding.ids for encoding in encodings), np.int64)
            weights = np.repeat(seen, [len(encoding.ids) for encoding in encodings])
            counts[row] += np.bincount(ids, weights=weights, minlength=size).astype(np.int64)
    plain = np.ones(size, bool)
    plain[:256] = False  # the byte tokens
    plain[list(tokenizer.get_added_tokens_decoder())] = False
    counts = counts[:, plain]
    owner, used = counts.argmax(axis=0), counts.max(axis=0) > 0
    return {bucket: int(((owner == row) & used).sum()) for row, bucket in enumerate(names)} | {
        "unseen": int((~used).sum())}


def budgets_for(setting: dict, base: dict[str, int], total: int) -> dict[str, int]:
    """``total`` merges between the buckets under ``setting``.

    ``base`` is ``allocation``'s count of each bucket, the unseen ids spread over the buckets in proportion. The
    setting's ``boost`` buckets are multiplied by its ``factor``, and what that adds is taken from the ``take_from``
    buckets (a list, or ``"all_other"``) in proportion to their share. The result is rounded to whole merges, the
    remainder going to the largest bucket, so it adds up to ``total``.
    """
    weights = {bucket: count for bucket, count in base.items() if bucket != "unseen"}
    share = {bucket: total * count / sum(weights.values()) for bucket, count in weights.items()}
    boost = [bucket for bucket in setting["boost"] if bucket in share]
    take = setting["take_from"]
    if take == "all_other":
        take = [bucket for bucket in share if bucket not in boost]
    take = [bucket for bucket in take if bucket in share]
    if set(take) & set(boost):
        raise ValueError(f"take_from has a boosted bucket: {take}")
    extra = sum((setting["factor"] - 1) * share[bucket] for bucket in boost)
    pool = sum(share[bucket] for bucket in take)
    if extra and extra > pool:
        raise ValueError(f"take_from {take} has {pool:.0f} merges, fewer than the {extra:.0f} the setting takes")
    new = dict(share)
    for bucket in boost:
        new[bucket] = share[bucket] * setting["factor"]
    if extra:
        for bucket in take:
            new[bucket] = share[bucket] - extra * share[bucket] / pool
    budgets = {bucket: round(value) for bucket, value in new.items()}
    budgets[max(budgets, key=budgets.get)] += total - sum(budgets.values())
    return budgets


def depths_for(budgets: dict[str, dict[str, int]], margin: float) -> dict[str, int]:
    """The depth each bucket is trained to: ``margin`` times its largest budget over the settings."""
    buckets = dict.fromkeys(bucket for one in budgets.values() for bucket in one)
    return {bucket: math.ceil(round(margin * max(one.get(bucket, 0) for one in budgets.values()), 9))
            for bucket in buckets}


def clause_values(base_row: dict, row: dict) -> dict:
    """The quantities the rule of #26 looks at, against ``base_row``, rounded to 1e-9."""
    rises = {lang: row[f"parity_{lang}"] - base_row[f"parity_{lang}"] for lang in OTHERS}
    worst = max(rises, key=rises.get)
    return {
        "ur_fall": round(base_row["parity_ur"] - row["parity_ur"], 9),
        "pa_fall": round(base_row["parity_pa"] - row["parity_pa"], 9),
        "rises": {lang: round(rise, 9) for lang, rise in rises.items()},
        "worst_other": worst, "worst_other_rise": round(rises[worst], 9),
        "en_fertility_rise": round(row["fertility_en"] - base_row["fertility_en"], 9),
        "code_change": round(row["code_tpu"] / base_row["code_tpu"] - 1, 9),
        "math_change": round(row["math_tpu"] / base_row["math_tpu"] - 1, 9),
        "parity_ur_plus_pa": round(row["parity_ur"] + row["parity_pa"], 9),
    }


def decide_budgets(base_row: dict, rows: list[dict], *, fall_min: float = 0.03, rise_max: float = 0.01,
                   domain_max: float = 0.01) -> dict:
    """The frozen rule of #26. A setting passes if, against ``base_row`` (E4, alpha 0.3, 262,144),

    * Urdu and Punjabi parity each fall by at least ``fall_min``,
    * no other focus language's parity rises by more than ``rise_max`` (English, whose parity is 1 by definition, is
      held by its fertility), and
    * code and math tokens per unit each change by less than ``domain_max``.

    Of the settings that pass, the one with the lowest Urdu plus Punjabi parity is ``adopted``, ties going to the
    earlier one; the control ``S0`` is never adopted. ``rows`` have a ``setting`` name each.
    """
    passing, reasons, candidates = [], [], []
    for row in rows:
        name, values = row["setting"], clause_values(base_row, row)
        failed = [f"{lang} parity falls by {values[f'{lang}_fall']:.4f}, under {fall_min}" for lang in TARGETS
                  if not values[f"{lang}_fall"] >= fall_min]
        failed += [f"{lang} parity rises by {rise:.4f}, over {rise_max}" for lang, rise in values["rises"].items()
                   if not rise <= rise_max]
        if not values["en_fertility_rise"] <= rise_max:
            failed.append(f"English fertility rises by {values['en_fertility_rise']:.4f}, over {rise_max}")
        failed += [f"{domain} tokens per unit change by {values[f'{domain}_change']:+.2%}, not under {domain_max:.0%}"
                   for domain in ("code", "math") if not abs(values[f"{domain}_change"]) < domain_max]
        if failed:
            reasons.append(f"{name} fails: " + "; ".join(failed))
            continue
        passing.append(name)
        control = " (the control, never adopted)" if name == CONTROL else ""
        reasons.append(f"{name} passes every clause{control}: Urdu parity falls by {values['ur_fall']:.4f} and "
                       f"Punjabi by {values['pa_fall']:.4f}")
        if name != CONTROL:
            candidates.append((values["parity_ur_plus_pa"], name))
    adopted = min(candidates, key=lambda one: one[0])[1] if candidates else None
    if adopted is None:
        reasons.append("no setting is adopted" + (" (only the control passes)" if passing else ""))
    else:
        reasons.append(f"{adopted} is adopted: the lowest Urdu plus Punjabi parity of the passing settings")
    return {"adopted": adopted, "passing": passing, "reasons": reasons}


def load_proxy_tokenizer(record: Path = PROXY_RECORD, root: Path = Path(".")) -> tuple[Path, str]:
    """The local ``tokenizer.json`` of the proxy tokenizer and its sha256, as ``record`` gives them. Every M4 step
    gets the proxy tokenizer through this: a missing file or another sha256 is an error that says how to rebuild it.
    """
    data = json.loads(Path(record).read_text(encoding="utf-8"))
    path = Path(root) / data["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path}: the proxy tokenizer is missing; rebuild with: {data['rebuild']}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != data["sha256"]:
        raise ValueError(f"{path}: sha256 is {sha}, not {data['sha256']} as {record} says; "
                         f"rebuild with: {data['rebuild']}")
    return path, sha


# The rest runs the experiment.


def _config(args) -> dict:
    return yaml.safe_load((args.exp / "settings.yaml").read_text(encoding="utf-8"))


def _write_counts(path: Path, counts: Counter) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".tmp")
    pq.write_table(pa.table({"piece": pa.array(list(counts), pa.string()),
                             "count": pa.array(list(counts.values()), pa.int64())}), part)
    part.replace(path)


def _read_counts(path: Path) -> Counter:
    table = pq.read_table(path)
    return Counter(dict(zip(table.column("piece").to_pylist(), table.column("count").to_pylist(), strict=True)))


def split(args) -> None:
    """The training pieces of every bucket under ``data/buckets``, and how often each held-out piece occurs under
    ``data/held_pieces``.
    """
    cfg = _config(args)
    corpus = Path(cfg["corpus"])
    counts = split_corpus(corpus, args.data / "buckets", workers=args.workers)
    print("training pieces: " + ", ".join(f"{bucket} {count:,}" for bucket, count in counts.items()), flush=True)
    documents, chars, _ = held_out_parts(corpus, args.e4_data / "pool", args.e3_data)
    print(f"held out {sum(chars.values()) / 1e6:.1f}M characters", flush=True)
    held = count_pieces(chain.from_iterable(documents.values()), workers=args.workers)
    for bucket, found in held.items():
        _write_counts(args.data / "held_pieces" / f"{bucket}.parquet", found)
    print("held-out pieces, different/all: " + ", ".join(
        f"{bucket} {len(found):,}/{sum(found.values()):,}" for bucket, found in held.items()), flush=True)


def allocate(args) -> None:
    """``allocation.csv``: where E4's tokenizer put its ids, each setting's budgets and the depths."""
    cfg = _config(args)
    pieces = {bucket: _read_counts(args.data / "held_pieces" / f"{bucket}.parquet") for bucket in BUCKETS}
    base = allocation(Path(cfg["e4_tokenizer"]), pieces)
    total = cfg["total_tokens"] - 256 - len(SPECIALS)
    if sum(base.values()) != total:
        raise ValueError(f"the E4 tokenizer has {sum(base.values())} merge ids, but total_tokens leaves {total}")
    budgets = {name: budgets_for(setting, base, total) for name, setting in cfg["settings"].items()}
    depths = depths_for(budgets, cfg["depth_margin"])
    rows = [{"bucket": bucket, "e4_ids": base[bucket], **{f"budget_{name}": one[bucket] for name, one in
                                                          budgets.items()}, "depth": depths[bucket],
             "tag": "measured"} for bucket in BUCKETS]
    rows.append({"bucket": "unseen", "e4_ids": base["unseen"],
                 **{f"budget_{name}": "" for name in budgets}, "depth": "", "tag": "measured"})
    write_csv(args.exp / "results" / "allocation.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def _budgets(args) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """The budgets of every setting and the depths, from ``allocation.csv``."""
    cfg = _config(args)
    table = pd.read_csv(args.exp / "results" / "allocation.csv").set_index("bucket").drop(index="unseen")
    budgets = {name: {bucket: int(value) for bucket, value in table[f"budget_{name}"].items()}
               for name in cfg["settings"]}
    return budgets, {bucket: int(value) for bucket, value in table["depth"].items()}


def _bucket_tokenizers(args, depths: dict[str, int]) -> dict[str, Path]:
    return {bucket: args.data / "tok" / "buckets" / f"{bucket}.json" for bucket in BUCKETS if depths[bucket] > 0}


def train(args) -> None:
    """Train the buckets (or ``--only`` one) to their depths into ``data/tok/buckets``. With ``--fraction``, a
    memory check: that share of the one bucket's pieces, into ``data/tok/_memcheck``.
    """
    cfg = _config(args)
    _, depths = _budgets(args)
    wanted = [args.only] if args.only else [bucket for bucket in BUCKETS if depths[bucket] > 0]
    if args.fraction is not None:
        if not args.only:
            raise ValueError("--fraction is a memory check of one bucket: it needs --only")
        pieces = thin(read_corpus(args.data / "buckets" / args.only), args.fraction)
        tokenizer = train_raw(pieces, 256 + depths[args.only], cfg["min_frequency"])
        out = save(tokenizer, args.data / "tok" / "_memcheck" / f"{args.only}.json")
        print(f"{args.only}, {args.fraction} of the pieces: {tokenizer.get_vocab_size() - 256:,} of "
              f"{depths[args.only]:,} tokens, {out}", flush=True)
        return
    done = train_buckets(args.data / "buckets", {bucket: depths[bucket] for bucket in wanted},
                         args.data / "tok" / "buckets", min_frequency=cfg["min_frequency"])
    for bucket, path in done.items():
        print(f"{bucket}: {Tokenizer.from_file(str(path)).get_vocab_size() - 256:,} of {depths[bucket]:,} tokens",
              flush=True)


def _setting_path(args, name: str, vocab: int) -> Path:
    """One folder per setting (and size), so that each tokenizer keeps its own ``budget_report.json``."""
    return args.data / "tok" / (name if vocab > PROXY_VOCAB else f"{name}_64k") / f"tokenizer_{vocab}.json"


def combine_settings(args) -> None:
    """One tokenizer of ``total_tokens`` per setting."""
    cfg = _config(args)
    budgets, depths = _budgets(args)
    paths = _bucket_tokenizers(args, depths)
    for name, one in budgets.items():
        out = combine(paths, one, cfg["total_tokens"], _setting_path(args, name, cfg["total_tokens"]), depths=depths)
        report = json.loads((out.parent / "budget_report.json").read_text(encoding="utf-8"))["buckets"]
        print(f"{name}: " + ", ".join(f"{bucket} {row['taken']:,}/{row['budget']:,}" for bucket, row in report.items())
              + f"; natural ends: {[b for b, row in report.items() if row['exhausted_naturally']]}", flush=True)


def _measurement(args) -> tuple[dict, list[dict], tuple, dict]:
    """What ``measure_tokenizer`` needs, as E4's sweep loads it."""
    sentences = flores.load_flores(args.flores, list(flores.LANGS))
    e3_results = args.e3_exp / "results"
    sets = domain_sets(args.e3_data, e3_results, args.e3_exp / "sources.yaml")
    check_against_e3(sets, e3_results)
    held = held_out_parts(Path(_config(args)["corpus"]), args.e4_data / "pool", args.e3_data)
    references = pd.read_csv(args.e4_exp / "results" / "references.csv").set_index("tokenizer")
    return sentences, sets, held, references.loc["o200k"].to_dict()


def check_baseline(row: dict, committed: dict) -> None:
    """Fail unless the recomputed E4 row is the committed one of ``sweep.csv``, to its six decimals."""
    for column, value in row.items():
        published = committed[column]
        same = (abs(value - float(published)) <= 5e-7 if isinstance(value, float) else str(value) == str(published))
        if not same:
            raise ValueError(f"baseline row, {column}: {value}, but sweep.csv has {published}")


def _interference_rows(args, combined: dict[str, Path]) -> list[dict]:
    """Interference per bucket of every tokenizer of ``combined``, one bucket's held-out pieces at a time."""
    reports = {name: json.loads((path.parent / "budget_report.json").read_text(encoding="utf-8"))["buckets"]
               for name, path in combined.items()}
    rows = []
    for bucket in BUCKETS:
        pieces = _read_counts(args.data / "held_pieces" / f"{bucket}.parquet")
        for name, path in combined.items():
            report = reports[name].get(bucket)
            if not pieces or report is None or report["tokenizer_sha256"] is None:
                continue
            share = interference(path, args.data / "tok" / "buckets" / f"{bucket}.json", pieces)
            rows.append({"setting": name, "bucket": bucket, "budget": report["budget"], "taken": report["taken"],
                         "duplicates_skipped": report["duplicates_skipped"], "rules_lost": report["rules_lost"],
                         "exhausted_naturally": report["exhausted_naturally"],
                         "held_pieces": sum(pieces.values()), "different_pieces": len(pieces),
                         "interference": share, "tag": "measured"})
            print(f"interference {name} {bucket}: {share:.4%}", flush=True)
    order = list(combined)
    return sorted(rows, key=lambda row: (order.index(row["setting"]), BUCKETS.index(row["bucket"])))


def _sweep_row(args, vocab: int) -> dict:
    """E4's committed row at ``vocab`` tokens and E4b's alpha, as strings."""
    sweep = pd.read_csv(args.e4_exp / "results" / "sweep.csv", dtype=str)
    alpha = str(_config(args)["e4_alpha"])
    return sweep[(sweep.alpha == alpha) & (sweep.vocab == str(vocab))].iloc[0].to_dict()


def measure(args) -> None:
    """``settings_rows.csv``: E4's row, recomputed and checked against ``sweep.csv``, then each setting; and
    ``interference.csv``.
    """
    cfg = _config(args)
    results = args.exp / "results"
    vocab = cfg["total_tokens"]
    sentences, sets, held, o200k = _measurement(args)
    committed = _sweep_row(args, vocab)
    paths = {BASELINE: Path(cfg["e4_tokenizer"])} | {name: _setting_path(args, name, vocab)
                                                     for name in cfg["settings"]}
    rows = []
    for name, path in paths.items():
        row, _ = measure_tokenizer(path, name, sentences, sets, held, o200k)
        if name == BASELINE:
            check_baseline(row, committed)
            print("baseline row reproduces E4", flush=True)
        rows.append({"setting": name, "vocab": vocab, **row})
        write_csv(results / "settings_rows.csv", rows)
        print(f"{name}: parity ur {row['parity_ur']:.4f} pa {row['parity_pa']:.4f}, mean Indic "
              f"{row['mean_indic_parity']:.4f}, en fertility {row['fertility_en']:.4f}, code {row['code_tpu']:.4f}, "
              f"math {row['math_tpu']:.4f}", flush=True)
    combined = {name: path for name, path in paths.items() if name != BASELINE}
    write_csv(results / "interference.csv", _interference_rows(args, combined))


def _e4_proxy(args) -> tuple[Path, str]:
    """E4's 64K cut, checked against the sha256 of E4's decision, and the command that rebuilds it."""
    path = Path(_config(args)["e4_proxy"])
    e4 = json.loads((args.e4_exp / "results" / "decision.json").read_text(encoding="utf-8"))["proxy"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != e4["sha256"]:
        raise ValueError(f"{path}: not E4's 64K cut ({e4['sha256']}); rebuild with: {e4['rebuild']}")
    return path, e4["rebuild"]


def _proxy(args, adopted: str | None) -> tuple[Path, str]:
    """The proxy tokenizer and what it is cut from."""
    cfg = _config(args)
    if adopted is None:
        return _e4_proxy(args)[0], f"E4's alpha {cfg['e4_alpha']} 64K cut: no setting passes the rule of #26"
    budgets, depths = _budgets(args)
    path = combine(_bucket_tokenizers(args, depths), budgets[adopted], PROXY_VOCAB,
                   _setting_path(args, adopted, PROXY_VOCAB), depths=depths)
    cut = truncate(_setting_path(args, adopted, cfg["total_tokens"]), PROXY_VOCAB, path.with_name("cut.json"))
    if cut.read_bytes() != path.read_bytes():
        raise ValueError(f"{path}: combining {PROXY_VOCAB} tokens is not the cut of {adopted} ({cut})")
    cut.unlink()
    return path, f"setting {adopted} of E4b, combined to {PROXY_VOCAB} tokens: byte-identical to its cut"


def _rows_at_proxy_size(args, adopted: str | None, proxy_row: dict, measurement: tuple) -> list[dict]:
    """The rows at ``PROXY_VOCAB`` that tell what bucketing does there from what the boost does: E4's cut (checked
    against ``sweep.csv``), the control combined to the same size, and the adopted setting, which is the proxy. The
    rule is not applied to them.
    """
    e4_row, _ = measure_tokenizer(_e4_proxy(args)[0], BASELINE, *measurement)
    check_baseline(e4_row, _sweep_row(args, PROXY_VOCAB))
    budgets, depths = _budgets(args)
    control = combine(_bucket_tokenizers(args, depths), budgets[CONTROL], PROXY_VOCAB,
                      _setting_path(args, CONTROL, PROXY_VOCAB), depths=depths)
    control_row, _ = measure_tokenizer(control, CONTROL, *measurement)
    rows = [(BASELINE, e4_row), (CONTROL, control_row)] + ([(adopted, proxy_row)] if adopted else [])
    return [{"setting": name, "vocab": PROXY_VOCAB, **row} for name, row in rows]


def decide(args) -> None:
    """Apply the rule to ``settings_rows.csv``: ``decision.json``, the proxy tokenizer and its record,
    ``settings_rows_64k.csv`` and the figure.
    """
    cfg = _config(args)
    results = args.exp / "results"
    rows = pd.read_csv(results / "settings_rows.csv").to_dict("records")
    base = next(row for row in rows if row["setting"] == BASELINE)
    settings = [row for row in rows if row["setting"] != BASELINE]
    decision = decide_budgets(base, settings)
    limits = decide_budgets.__kwdefaults__
    values = {row["setting"]: {k: v for k, v in clause_values(base, row).items() if k != "rises"} for row in settings}
    decision |= {"baseline": f"E4 alpha {cfg['e4_alpha']}, {cfg['total_tokens']} tokens",
                 "rule": {**limits, "control": CONTROL}, "values": values, "tag": "measured"}
    _write_json(results / "decision.json", decision)
    print("\n".join(decision["reasons"]), flush=True)

    adopted = decision["adopted"]
    path, source = _proxy(args, adopted)
    if adopted is not None:  # the proxy's own interference, beside the settings'
        table = pd.read_csv(results / "interference.csv").to_dict("records")
        table = [row for row in table if not str(row["setting"]).endswith("_64k")]
        write_csv(results / "interference.csv", table + _interference_rows(args, {f"{adopted}_64k": path}))
    measurement = _measurement(args)
    row, _ = measure_tokenizer(path, "proxy", *measurement)
    write_csv(results / "settings_rows_64k.csv", _rows_at_proxy_size(args, adopted, row, measurement))
    tokenizer = Tokenizer.from_file(str(path))
    wanted = ["mean_indic_fertility", "mean_indic_parity", "fertility_en", *[f"fertility_{lang}" for lang in INDIC],
              *[f"parity_{lang}" for lang in INDIC], "code_tpu", "math_tpu"]
    record = {
        "source": source, "setting": adopted, "path": path.as_posix(), "vocab": tokenizer.get_vocab_size(),
        "sha256": row["tokenizer_sha256"], "bytes": path.stat().st_size, "eos_id": tokenizer.token_to_id(EOT),
        "rebuild": "experiments/E4b/run.sh" if adopted is not None else _e4_proxy(args)[1],
        "licence": "research use only: the corpus has xLAM rows",
        "rows": {key: round(row[key], 6) for key in wanted}, "tag": "measured",
    }
    _write_json(results / "proxy_tokenizer.json", record)
    print(f"proxy: {record['source']}; sha256 {record['sha256']}", flush=True)
    for figure in budget_parity.draw(results / "settings_rows.csv", args.figures):
        print(f"wrote {figure}")
    print(f"adopted: {adopted or 'none'}", flush=True)


STEPS = {"split": split, "allocate": allocate, "train": train, "combine": combine_settings, "measure": measure,
         "decide": decide}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, step in STEPS.items():
        command = commands.add_parser(name, help=step.__doc__.split("\n")[0])
        command.add_argument("--exp", type=Path, default=Path("experiments/E4b"))
        command.add_argument("--data", type=Path, default=Path("data/E4b"))
        command.add_argument("--e4-exp", type=Path, default=Path("experiments/E4"))
        command.add_argument("--e4-data", type=Path, default=Path("data/E4"))
        command.add_argument("--e3-exp", type=Path, default=Path("experiments/E3"))
        command.add_argument("--e3-data", type=Path, default=Path("data/E3"))
        command.add_argument("--flores", type=Path, default=Path("data/flores200"))
        command.add_argument("--figures", type=Path, default=Path("figures"))
        if name == "split":
            command.add_argument("--workers", type=int, default=8)
        if name == "train":
            command.add_argument("--only", choices=BUCKETS)
            command.add_argument("--fraction", type=float)
    args = parser.parse_args(argv)
    STEPS[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
