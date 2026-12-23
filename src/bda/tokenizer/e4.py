"""E4: the vocab sweep over one BPE training per alpha, and the frozen rule that picks the vocabulary size.

``train`` learns ``VOCABS[-1]`` tokens once per alpha, ``sweep`` cuts that tokenizer to every size in ``VOCABS``
and measures it, ``decide`` applies ``decide_vocab`` to the table, and ``checks`` reproduces the side numbers of the
notes: the rule with a limit changed, the digit-run bound and the held-out sizes. Tokenizers are written under ``data/``;
only the tables, the decision and, if small enough, the 64K proxy tokenizer are committed.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken
import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from bda.fetch.sample import read_sample
from bda.figures import vocab_knee
from bda.tokenizer import flores
from bda.tokenizer.corpus import MANIFEST, NEWLINE, _prefix, _require, _write_json
from bda.tokenizer.e2 import parity_rows, write_csv
from bda.tokenizer.fertility import fertility
from bda.tokenizer.registry import TOKENIZERS, counter_from_file, load_counter
from bda.tokenizer.train_bpe import SPECIALS, train_bpe
from bda.tokenizer.truncate import truncate
from bda.tokenizer.units import count_units

VOCABS = (65_536, 98_304, 131_072, 163_840, 196_608, 229_376, 262_144, 327_680)
PROXY_VOCAB = 65_536
PROXY_MAX_BYTES = 5_000_000  # a larger proxy tokenizer.json is not committed
INDIC = [short for short in flores.LANGS.values() if short != "en"]
REFERENCES = ("gemma-4", "sarvam-30b", "o200k", "brahmic-131k")
HELD_OUT_CAP = 400_000_000  # characters of one part's held-out documents; only English has more
BUDGET_TOKENS, MIN_COUNT = 10e12, 1e5  # an id is under-trained if the budget would show it fewer times than this


def embedding_share(vocab: int, d_model: int = 6144, n_params: float = 40e9, tied: bool = False) -> float:
    """The share of a model's parameters that the input and output embeddings take (one table if ``tied``)."""
    return (1 if tied else 2) * vocab * d_model / n_params


def token_counts(tokenizer: Tokenizer, texts: Iterable[str], batch: int = 1000) -> np.ndarray:
    """How often each id of ``tokenizer`` occurs in ``texts``."""
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    counts, texts = np.zeros(size, np.int64), iter(texts)
    while documents := list(islice(texts, batch)):
        encodings = tokenizer.encode_batch_fast(documents, add_special_tokens=False)
        ids = np.fromiter(chain.from_iterable(encoding.ids for encoding in encodings), np.int64)
        counts += np.bincount(ids, minlength=size)
    return counts


def _share_under(freq: np.ndarray, tokenizer: Tokenizer, budget_tokens: float, min_count: float) -> float:
    """The share of the ids that are not added tokens with ``freq × budget_tokens < min_count``."""
    plain = np.ones(len(freq), bool)
    plain[list(tokenizer.get_added_tokens_decoder())] = False
    return float((freq[plain] * budget_tokens < min_count).mean())


def undertrained_share(tokenizer: Tokenizer, sample_texts: Iterable[str], budget_tokens: float = BUDGET_TOKENS,
                       min_count: float = MIN_COUNT) -> float:
    """The share of non-special ids that a training budget would show fewer than ``min_count`` times, going by their
    frequency in ``sample_texts``. An id the sample never has counts as under-trained, so the sample has to be far
    larger than ``budget_tokens / min_count`` tokens for the number not to depend on its size.
    """
    counts = token_counts(tokenizer, sample_texts)
    return _share_under(counts / counts.sum(), tokenizer, budget_tokens, min_count)


def mixture_frequencies(counts: dict[str, np.ndarray], chars: dict[str, int],
                        shares: dict[str, float]) -> np.ndarray:
    """Each id's frequency in a corpus with ``shares`` of its characters from each part, going by a sample of each
    part (``counts`` over ``chars`` characters), however large the samples are.
    """
    per_char = sum(shares[part] * counts[part] / chars[part] for part in counts)
    return per_char / per_char.sum()


def held_out(part_file: Path, skip: int, max_chars: int | None = None) -> Iterator[str]:
    """The documents of one part after its first ``skip``, with their newlines back, up to ``max_chars``."""
    chars = 0
    with Path(part_file).open(encoding="utf-8", newline="\n") as file:
        for line in islice(file, skip, None):
            text = line.removesuffix("\n").replace(NEWLINE, "\n")
            chars += len(text)
            if max_chars is not None and chars > max_chars:
                return
            yield text


def decide_vocab(rows: pd.DataFrame, *, parity_max: float = 1.25, gain_min: float = 0.01,
                 undertrained_max: float = 0.05, code_slack: float = 0.02) -> dict:
    """The frozen rule. A size passes at an alpha if

    * every ``parity_<lang>`` is at most ``parity_max``, or the next size in the table lowers the mean Indic
      fertility by less than ``gain_min`` (the largest size has no next one),
    * ``undertrained_share`` is at most ``undertrained_max``, and
    * ``code_tpu`` and ``math_tpu`` are each at most ``1 + code_slack`` times o200k's.

    The smallest size that passes at some alpha is chosen (``vocab``), and among the alphas that pass there the one
    with the lowest mean Indic parity (``alpha``). Both are None if nothing passes. ``reasons`` says why each smaller
    size failed and why the chosen one passed.
    """
    languages = [column for column in rows.columns if column.startswith("parity_")]
    if not languages:
        raise ValueError("no parity_<lang> columns to apply the rule to")
    gains = {}
    for _, group in rows.groupby("alpha"):
        group = group.sort_values("vocab")
        fert = group["mean_indic_fertility"]
        gains.update(((fert - fert.shift(-1)) / fert).to_dict())

    reasons = []
    for vocab, group in rows.groupby("vocab", sort=True):
        passing = []
        for index, row in group.sort_values("alpha").iterrows():
            over = [column.removeprefix("parity_") for column in languages if not row[column] <= parity_max]
            gain = gains[index]
            knee = gain < gain_min  # False for NaN, the largest size
            next_text = "no next size" if pd.isna(gain) else f"next size gains {gain:.2%}"
            failed = []
            if over and not knee:
                failed.append(f"parity over {parity_max} in {len(over)} of {len(languages)} languages and {next_text}")
            if not row["undertrained_share"] <= undertrained_max:
                failed.append(f"under-trained share {row['undertrained_share']:.2%} over {undertrained_max:.0%}")
            for domain in ("code", "math"):
                ratio = row[f"{domain}_tpu"] / row[f"o200k_{domain}_tpu"] - 1
                if not row[f"{domain}_tpu"] <= row[f"o200k_{domain}_tpu"] * (1 + code_slack):
                    failed.append(f"{domain} tokens per unit {ratio:+.1%} against o200k, over {code_slack:+.0%}")
            if failed:
                reasons.append(f"{vocab} (alpha {row['alpha']}): " + "; ".join(failed))
            else:
                why = (f"{next_text}, under {gain_min:.0%}" if over
                       else f"parity at most {parity_max} in every language")
                passing.append((row["mean_indic_parity"], row["alpha"], why))
        if passing:
            parity, alpha, why = min(passing)
            reasons.append(f"{vocab} passes at alpha {', '.join(str(a) for _, a, _ in passing)}: {why}; alpha {alpha} "
                           f"has the best mean Indic parity, {parity:.3f}")
            return {"vocab": int(vocab), "alpha": float(alpha), "reasons": reasons}
    reasons.append("no size in the table passes the rule at any alpha")
    return {"vocab": None, "alpha": None, "reasons": reasons}


def slice_corpus(corpus_dir: Path, fraction: float, out: Path) -> Path:
    """Write to ``out`` a corpus with the first ``fraction`` of the characters of every part of ``corpus_dir``.

    Each part is a prefix of whole documents, so the slice has the same mix, and the same input gives the same
    slice.
    """
    corpus_dir, out = Path(corpus_dir), Path(out)
    record = json.loads((corpus_dir / MANIFEST).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    parts = {name: {**part, **_prefix(corpus_dir / f"{name}.txt", round(part["chars"] * fraction), out / f"{name}.txt")}
             for name, part in record["parts"].items()}
    _write_json(out / MANIFEST, {"alpha": record.get("alpha"), "fraction": fraction,
                                 "chars": sum(part["chars"] for part in parts.values()),
                                 "bytes": sum(part["bytes"] for part in parts.values()), "parts": parts})
    return out


# The rest measures the tokenizers of the sweep.


def domain_sets(e3_data: Path, e3_results: Path, e3_sources: Path) -> list[dict]:
    """E3's code, math, science and agentic documents, each set with its units counted once, as E3 counts them."""
    cfg = yaml.safe_load(e3_sources.read_text(encoding="utf-8"))
    wanted = [("code", key, f"code.{key}", "code", lang["lexer"]) for key, lang in cfg["code"]["languages"].items()]
    wanted += [(name, cfg[name]["id"], cfg[name]["id"], cfg[name]["unit"], None) for name in ("math", "science")]
    wanted += [("agentic", part, f"{cfg['agentic']['id']}.{part}", spec["unit"], None)
               for part, spec in cfg["agentic"]["parts"].items()]
    sets = []
    for domain, part, stem, unit, lexer in wanted:
        path, _ = _require(e3_data, e3_results, stem)  # the documents E3 measured, by sha256
        counted = [(text, n) for text in read_sample(path).column("text").to_pylist()
                   if (n := count_units(text, unit, lexer=lexer))]
        texts = [text for text, _ in counted]
        sets.append({"domain": domain, "part": part, "unit": unit, "texts": texts, "units": sum(n for _, n in counted),
                     "chars": sum(len(unicodedata.normalize("NFC", text)) for text in texts)})
        print(f"units: {domain} {part} {sets[-1]['units']:,}", flush=True)
    return sets


def domain_rows(count, sets: list[dict]) -> list[dict]:
    """Tokens per unit for every set and for code as a whole. ``count`` gives the tokens of a list of documents."""
    rows = []
    for one in sets:
        rows.append({key: one[key] for key in ("domain", "part", "unit", "units", "chars")}
                    | {"tokens": count(one["texts"])})
    code = [row for row in rows if row["domain"] == "code"]
    rows.append(code[0] | {"part": "all"} | {key: sum(row[key] for row in code)
                                             for key in ("units", "chars", "tokens")})
    return [row | {"fertility": row["tokens"] / row["units"], "tokens_per_char": row["tokens"] / row["chars"]}
            for row in rows]


def check_against_e3(sets: list[dict], e3_results: Path) -> None:
    """Fail unless these sets, counted with o200k, give E3's published o200k rows."""
    encoding = tiktoken.get_encoding("o200k_base")
    rows = domain_rows(lambda texts: sum(len(ids) for ids in encoding.encode_ordinary_batch(texts)), sets)
    with (e3_results / "domain_fertility.csv").open(encoding="utf-8") as handle:
        e3 = {(r["domain"], r["part"]): r for r in csv.DictReader(handle) if r["tokenizer"] == "o200k"}
    for row in rows:
        published = e3[row["domain"], row["part"]]
        if (row["tokens"], row["units"]) != (int(published["tokens"]), int(published["units"])):
            raise ValueError(f"{row['domain']} {row['part']}: {row['tokens']} tokens over {row['units']} units, "
                             f"but E3 has {published['tokens']} over {published['units']}")
    print(f"o200k reproduces E3 on all {len(rows)} domain rows", flush=True)


def held_out_parts(corpus: Path, pool: Path, e3_data: Path) -> tuple[dict, dict, dict]:
    """For each part of the training corpus, documents it was not trained on: what follows the training prefix in the
    part's pool, and for code, math and JSON also E3's documents, which the corpus leaves out. Returns the documents,
    their characters and the part's share of the training corpus.
    """
    record = json.loads((Path(corpus) / MANIFEST).read_text(encoding="utf-8"))
    total = sum(part["chars"] for part in record["parts"].values())
    e3 = {name: name for name in record["parts"] if name.startswith("code.")}
    e3 |= {"math": "finemath", "json": "xlam-60k.calls"}
    documents, chars, shares = {}, {}, {}
    for name, part in record["parts"].items():
        documents[name] = list(held_out(pool / f"{name}.txt", part["docs"], HELD_OUT_CAP))
        if name in e3:
            documents[name] += read_sample(e3_data / f"{e3[name]}.parquet").column("text").to_pylist()
        chars[name] = sum(map(len, documents[name]))
        shares[name] = part["chars"] / total
    return documents, chars, shares


def undertrained(tokenizer: Tokenizer, documents: dict, chars: dict, shares: dict) -> dict:
    """``undertrained_share`` at the training mix, from the held-out documents of every part; the same from every
    other document only, to show how much it depends on the size of the sample; and the share of ids never seen.
    """
    halves = [{name: token_counts(tokenizer, docs[start::2]) for name, docs in documents.items()} for start in (0, 1)]
    counts = {name: halves[0][name] + halves[1][name] for name in documents}
    half_chars = {name: sum(map(len, docs[0::2])) for name, docs in documents.items()}
    freq = mixture_frequencies(counts, chars, shares)
    sampled = sum(int(c.sum()) for c in counts.values())
    return {
        "undertrained_share": _share_under(freq, tokenizer, BUDGET_TOKENS, MIN_COUNT),
        "undertrained_share_half_sample": _share_under(
            mixture_frequencies(halves[0], half_chars, shares), tokenizer, BUDGET_TOKENS, MIN_COUNT),
        "zero_share": _share_under(freq, tokenizer, 1, np.finfo(float).tiny),
        "held_out_tokens": sampled,
    }


def references(e2_results: Path, e3_results: Path) -> list[dict]:
    """The published tokenizers the sweep is compared with, from E2's and E3's tables."""
    e2 = pd.read_csv(e2_results / "fertility.csv")
    parity = pd.read_csv(e2_results / "parity.csv")
    e3 = pd.read_csv(e3_results / "domain_fertility.csv")
    rows = []
    for name in REFERENCES:
        counter = load_counter(name)
        fert = e2[(e2.tokenizer == name) & (e2.short != "en")]
        par = parity[(parity.tokenizer == name) & (parity.short != "en")]
        domain = e3[e3.tokenizer == name].set_index(["domain", "part"]).fertility
        rows.append({"tokenizer": name, "revision": counter.revision, "vocab": _size(name),
                     "mean_indic_fertility": fert.fertility.mean(), "mean_indic_parity": par.parity.mean(),
                     "code_tpu": domain["code", "all"], "math_tpu": domain["math", "finemath"], "tag": "measured"})
    return rows


def _size(name: str) -> int:
    if name == "o200k":
        return tiktoken.get_encoding("o200k_base").n_vocab
    path = hf_hub_download(TOKENIZERS[name]["repo"], "tokenizer.json", revision=TOKENIZERS[name]["revision"])
    return Tokenizer.from_file(path).get_vocab_size(with_added_tokens=True)


def measure_tokenizer(path: Path, name: str, sentences: dict, sets: list[dict], held: tuple[dict, dict, dict],
                      o200k: dict) -> tuple[dict, list[dict]]:
    """Everything the sweep measures about one ``tokenizer.json``: the wide row (``sweep.csv`` without ``alpha``,
    ``vocab`` and ``chosen``) and the long rows (``fertility.csv`` without ``alpha`` and ``vocab``).

    ``sentences`` is FLORES by code (``flores.load_flores``), ``sets`` is ``domain_sets``, ``held`` is
    ``held_out_parts`` of the training corpus, and ``o200k`` has o200k's ``code_tpu`` and ``math_tpu``.
    """
    tokenizer = Tokenizer.from_file(str(path))
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    counter = counter_from_file(name, Path(path))
    flores_rows = [{"tokenizer": counter.name, "revision": counter.revision, "lang": code,
                    "short": flores.LANGS[code], **fertility(counter, texts, "word")}
                   for code, texts in sentences.items()]
    fert = {row["short"]: row["fertility"] for row in flores_rows}
    parity = {row["short"]: row["parity"] for row in parity_rows(flores_rows)}
    domains = domain_rows(lambda texts, t=tokenizer: int(token_counts(t, texts).sum()), sets)
    tpu = {(row["domain"], row["part"]): row["fertility"] for row in domains}
    row = {"merges": vocab - 256 - len(SPECIALS),
           "tokenizer_sha256": counter.revision.removeprefix("sha256:"),
           "mean_indic_fertility": float(np.mean([fert[lang] for lang in INDIC])),
           "mean_indic_parity": float(np.mean([parity[lang] for lang in INDIC])),
           "fertility_en": fert["en"], **{f"fertility_{lang}": fert[lang] for lang in INDIC},
           **{f"parity_{lang}": parity[lang] for lang in INDIC},
           "code_tpu": tpu["code", "all"], "math_tpu": tpu["math", "finemath"],
           "science_tpu": tpu["science", "pes2o"], "query_tpu": tpu["agentic", "query"],
           "calls_tpu": tpu["agentic", "calls"],
           "o200k_code_tpu": o200k["code_tpu"], "o200k_math_tpu": o200k["math_tpu"],
           **undertrained(tokenizer, *held),
           "embedding_share": embedding_share(vocab), "embedding_share_tag": "estimate",
           "tag": "measured"}
    long = [{"domain": "flores", "part": r["short"], "unit": "word",
             **{key: r[key] for key in ("tokens", "units", "fertility", "tokens_per_char")},
             "tag": "measured"} for r in flores_rows]
    long += [{**{key: r[key] for key in ("domain", "part", "unit", "tokens", "units", "fertility",
                                         "tokens_per_char")}, "tag": "measured"} for r in domains]
    return row, long


def sweep(args) -> None:
    """Cut every alpha's tokenizer to every size and measure it: ``sweep.csv``, ``fertility.csv``, ``references.csv``."""
    results = args.exp / "results"
    e3_data, e3_results = args.e3_data, args.e3_exp / "results"
    sentences = flores.load_flores(args.flores, list(flores.LANGS))
    sets = domain_sets(e3_data, e3_results, args.e3_exp / "sources.yaml")
    check_against_e3(sets, e3_results)
    refs = references(args.e2_exp / "results", e3_results)
    write_csv(results / "references.csv", refs)
    o200k = next(row for row in refs if row["tokenizer"] == "o200k")

    wide, long = [], []
    for alpha in args.alphas:
        folder = args.data / "tok" / f"alpha{alpha}"
        held = held_out_parts(args.corpus[alpha], args.data / "pool", e3_data)
        print(f"alpha {alpha}: held out " + ", ".join(f"{n} {c / 1e6:.1f}M" for n, c in held[1].items()), flush=True)
        for vocab in VOCABS:
            path = truncate(folder / f"tokenizer_{VOCABS[-1]}.json", vocab, folder / f"tokenizer_{vocab}.json")
            measured, rows = measure_tokenizer(path, f"ours-{alpha}-{vocab}", sentences, sets, held, o200k)
            row = {"alpha": alpha, "vocab": vocab, **measured, "chosen": 0}
            wide.append(row)
            long += [{"alpha": alpha, "vocab": vocab, **r} for r in rows]
            print(f"alpha {alpha} vocab {vocab}: mean Indic fertility {row['mean_indic_fertility']:.4f}, parity "
                  f"{row['mean_indic_parity']:.3f}, code {row['code_tpu']:.4f}, math {row['math_tpu']:.4f}, "
                  f"under-trained {row['undertrained_share']:.3%}", flush=True)
            write_csv(results / "sweep.csv", wide)
            write_csv(results / "fertility.csv", long)


def rule_variants(rows: pd.DataFrame) -> list[dict]:
    """``decide_vocab`` with one or two limits changed, to show which one binds. These are not the decision."""
    limits = decide_vocab.__kwdefaults__
    changes = [
        ("none (as frozen)", rows, {}),
        ("parity limit 1.30", rows, {"parity_max": 1.30}),
        ("parity limit 1.35", rows, {"parity_max": 1.35}),
        ("no parity clause", rows, {"parity_max": float("inf")}),
        ("code and math slack 2.5%", rows, {"code_slack": 0.025}),
        ("parity 1.35 and slack 2.5%", rows, {"parity_max": 1.35, "code_slack": 0.025}),
        ("knee at 3.5% and slack 2.5%", rows, {"gain_min": 0.035, "code_slack": 0.025}),
    ]
    # the largest size has no next size; counting that as the knee is the same as waiving its parity limit
    waived = rows.copy()
    columns = [column for column in rows.columns if column.startswith("parity_")]
    waived.loc[waived.vocab == waived.vocab.max(), columns] = 0.0
    changes.append(("no next size counts as meeting the knee clause", waived, {}))
    out = []
    for change, table, changed in changes:
        decision = decide_vocab(table, **{**limits, **changed})
        out.append({"change": change, **{key: "" if decision[key] is None else decision[key]
                                         for key in ("vocab", "alpha")}, "tag": "measured"})
    return out


def digit_bound(texts: Iterable[str]) -> tuple[int, int]:
    """The digits in ``texts``, and the tokens their runs take in groups of up to three, as o200k splits them. The
    difference is the most that one token per digit can cost over o200k.
    """
    digits = groups = 0
    for text in texts:
        for run in re.findall(r"\d+", text):
            digits += len(run)
            groups += (len(run) + 2) // 3
    return digits, groups


def checks(args) -> None:
    """Write ``rule_variants.csv``, ``digit_bound.csv`` and ``held_out.csv``."""
    results = args.exp / "results"
    write_csv(results / "rule_variants.csv", rule_variants(pd.read_csv(results / "sweep.csv")))

    e3 = pd.read_csv(args.e3_exp / "results/domain_fertility.csv")
    cfg = yaml.safe_load((args.e3_exp / "sources.yaml").read_text(encoding="utf-8"))
    rows = []
    for domain, part, stems in (("math", "finemath", [cfg["math"]["id"]]),
                                ("code", "all", [f"code.{key}" for key in cfg["code"]["languages"]])):
        paths = [_require(args.e3_data, args.e3_exp / "results", stem)[0] for stem in stems]
        digits, groups = digit_bound(text for path in paths for text in read_sample(path).column("text").to_pylist())
        o200k = int(e3[(e3.tokenizer == "o200k") & (e3.domain == domain) & (e3.part == part)].tokens.iloc[0])
        rows.append({"domain": domain, "digits": digits, "three_digit_groups": groups, "extra_tokens": digits - groups,
                     "o200k_tokens": o200k, "extra_share": (digits - groups) / o200k, "tag": "measured"})
    write_csv(results / "digit_bound.csv", rows)

    sizes = []
    for alpha in args.alphas:
        documents, chars, shares = held_out_parts(args.corpus[alpha], args.data / "pool", args.e3_data)
        sizes += [{"alpha": alpha, "part": part, "docs": len(documents[part]), "chars": chars[part],
                   "training_share": shares[part], "tag": "measured"} for part in documents]
    write_csv(results / "held_out.csv", sizes)


def decide(args) -> None:
    """Apply the rule to ``sweep.csv``; write ``decision.json``, mark the row, draw the figure and keep the proxy."""
    results = args.exp / "results"
    rows = pd.read_csv(results / "sweep.csv")
    decision = decide_vocab(rows)
    limits = decide_vocab.__kwdefaults__
    chosen = (rows.vocab == decision["vocab"]) & (rows.alpha == decision["alpha"])
    text = pd.read_csv(results / "sweep.csv", dtype=str)
    text["chosen"] = chosen.astype(int)
    text.to_csv(results / "sweep.csv", index=False, lineterminator="\n")

    # the proxy is a cut of the chosen alpha; with no size chosen, of the alpha with the best parity at the largest one
    alpha = decision["alpha"]
    fallback, basis = alpha is None, "the alpha the rule chose"
    if fallback:
        largest = rows[rows.vocab == rows.vocab.max()]
        alpha = float(largest.loc[largest.mean_indic_parity.idxmin(), "alpha"])
        basis = f"fallback, the rule chose none: best mean Indic parity at {int(rows.vocab.max())}"
    folder = args.data / "tok" / f"alpha{alpha}"
    proxy = truncate(folder / f"tokenizer_{VOCABS[-1]}.json", PROXY_VOCAB, folder / f"tokenizer_{PROXY_VOCAB}.json")
    size, digest = proxy.stat().st_size, hashlib.sha256(proxy.read_bytes()).hexdigest()
    committed = size < PROXY_MAX_BYTES
    target = results / "proxy_64k_tokenizer.json"
    target.unlink(missing_ok=True)
    if committed:
        shutil.copyfile(proxy, target)
    decision |= {"rule": {"vocabs": list(VOCABS), **limits, "budget_tokens": BUDGET_TOKENS, "min_count": MIN_COUNT},
                 "proxy": {"alpha": alpha, "alpha_is_fallback": fallback, "alpha_basis": basis,
                           "vocab": PROXY_VOCAB, "bytes": size, "sha256": digest,
                           "committed": committed,
                           "rebuild": f"python -m bda.tokenizer.e4 train --corpus data/E4/alpha{alpha} --out "
                                      f"data/E4/tok/alpha{alpha}/tokenizer_{VOCABS[-1]}.json && python -c \"from "
                                      f"bda.tokenizer.truncate import truncate; truncate('data/E4/tok/alpha{alpha}/"
                                      f"tokenizer_{VOCABS[-1]}.json', {PROXY_VOCAB}, 'data/E4/tok/alpha{alpha}/"
                                      f"tokenizer_{PROXY_VOCAB}.json')\""}}
    _write_json(results / "decision.json", decision)
    for path in vocab_knee.draw(results / "sweep.csv", results / "references.csv", args.figures):
        print(f"wrote {path}")
    print(f"vocab {decision['vocab']}, alpha {decision['alpha']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cut = commands.add_parser("slice", help="write a prefix of every part of a corpus")
    cut.add_argument("--corpus", type=Path, required=True)
    cut.add_argument("--fraction", type=float, required=True)
    cut.add_argument("--out", type=Path, required=True)
    train = commands.add_parser("train", help="train one tokenizer")
    train.add_argument("--corpus", type=Path, required=True)
    train.add_argument("--vocab", type=int, default=VOCABS[-1])
    train.add_argument("--out", type=Path, required=True)
    for name, text in (("sweep", "measure every size of every alpha"), ("decide", "apply the rule"),
                       ("checks", "rule variants, digit-run bound and held-out sizes")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--exp", type=Path, default=Path("experiments/E4"))
        command.add_argument("--data", type=Path, default=Path("data/E4"))
        command.add_argument("--figures", type=Path, default=Path("figures"))
        command.add_argument("--flores", type=Path, default=Path("data/flores200"))
        command.add_argument("--e2-exp", type=Path, default=Path("experiments/E2"))
        command.add_argument("--e3-exp", type=Path, default=Path("experiments/E3"))
        command.add_argument("--e3-data", type=Path, default=Path("data/E3"))
        command.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
        command.add_argument("--trained", default="alpha{alpha}",
                             help="the corpus each tokenizer was trained on, as a folder under --data")
    args = parser.parse_args(argv)
    if args.command == "slice":
        slice_corpus(args.corpus, args.fraction, args.out)
    elif args.command == "train":
        train_bpe(args.corpus, args.vocab, args.out, specials=SPECIALS)
    else:
        args.corpus = {alpha: args.data / args.trained.format(alpha=alpha) for alpha in args.alphas}
        {"sweep": sweep, "decide": decide, "checks": checks}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
