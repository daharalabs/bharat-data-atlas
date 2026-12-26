import json
import math
import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tokenizers import Tokenizer

from bda.atlas.registry import Source, load_registry
from bda.fetch import extra
from bda.proxy import arm_pools, capacity, kaggle, pools
from bda.proxy.mixture import MixtureSampler, load_mix
from bda.proxy.shards import discover_shards, shard_set_sha256, write_shard

ROOT = Path(__file__).parents[2]
B0_MIX = ROOT / "experiments" / "B0" / "mix.yaml"
ARMS = ROOT / "experiments" / "E6" / "arms.yaml"
INDIC = ["hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as"]
NEED = 10_999_071  # 1.1 x 10% of 99,991,552

B0 = namedtuple("B0", "root pools eval_texts tokenizer_sha256")


def arm(source="x", split="alpha0.3", languages=("hi", "bn", "ta"), fetch="sample", status="green") -> dict:
    return {"id": f"E6-{source}", "source": source, "lane": f"e6.{source}", "split": split,
            "languages": list(languages), "target_slice": "indic_mean", "fetch": fetch, "status": status,
            "licence": "CC0-1.0", "included": True, "reason": "r"}


def arms_table() -> dict[str, dict]:
    return {entry["id"]: entry for entry in yaml.safe_load(ARMS.read_text(encoding="utf-8"))}


def text_of(prefix: str, i: int, words: int = 12) -> str:
    return " ".join(f"{prefix}{i}w{k}" for k in range(words))


def texts(prefix: str, count: int, words: int = 12) -> list[str]:
    return [text_of(prefix, i, words) for i in range(count)]


def docs(source: str, lang: str | None, items: list[str]) -> list[tuple[str, str, str | None]]:
    return [(pools._doc_id(source, text), text, lang) for text in items]


def fake_draw(by_lang: dict, *, capped=False, short_by_chars=0):
    """A draw over fixed texts; ``by_lang`` is ``lang (or None) -> [(doc_id, text, lang)]``."""

    def draw(lang, max_chars):
        return arm_pools.Draw(docs=list(by_lang[lang]), capped=capped, short_by_chars=short_by_chars,
                              record={"sha256": "0" * 64, "max_chars": max_chars})

    return draw


def build(entry, out, tokenizer, by_lang, *, run_tokens=4_000, eval_texts=(), shares=None, **kwargs):
    return arm_pools.build_arm(entry, out, tokenizer, list(eval_texts), draw=fake_draw(by_lang, **kwargs),
                               run_tokens=run_tokens, shares=shares or {"hi": 0.5, "bn": 0.3, "ta": 0.2})


def record_of(out: Path, entry: dict) -> dict:
    return json.loads((out / "records" / f"{entry['id']}.json").read_text(encoding="utf-8"))


def decoded(shards, tokenizer) -> list[str]:
    return list(pools.shard_texts(shards, tokenizer))


def make_b0(tmp: Path, tokenizer: Path, count: int = 250) -> B0:
    """A B0 of the committed mix's pack names, over tiny documents."""
    root = tmp / "b0"
    mix = yaml.safe_load(B0_MIX.read_text(encoding="utf-8"))
    lanes = {"fineweb-edu": "english", "code": "code", **{p: "math_stem" for p in mix["packs"]["math_stem"]},
             **{p: "indic" for p in mix["packs"]["indic"]}}
    infos = {"train": [], "eval": []}
    for name, lane in lanes.items():
        items = [(f"{name}-{i}", text) for i, text in enumerate(texts(name.replace(".", "").replace("-", ""), count))]
        infos["train"].append(write_shard(items, tokenizer, root / "shards" / "train" / name, pack_id=name,
                                          lane=lane, split="train", source_id=name, lang=None,
                                          sources=[{"source": name}]))
    eval_texts = texts("heldout", 4, words=100)
    infos["eval"].append(write_shard([(f"e{i}", text) for i, text in enumerate(eval_texts)], tokenizer,
                                     root / "shards" / "eval" / "math", pack_id="math", lane="math_stem",
                                     split="eval", slice_name="math", source_id="finemath", lang="en"))
    rows = [{"split": split, "name": info.stem.name, "lane": info.lane, "tokens": info.token_count,
             "docs": info.doc_count, "manifest_sha256": info.manifest_sha256, "licence": "ODC-By-1.0",
             "path": f"shards/{split}/{info.stem.name}"}
            for split, found in infos.items() for info in found]
    sha = infos["train"][0].tokenizer_sha256
    summary = {"setup": {"tokenizer_sha256": sha}, "train_eval_intersection": 0,
               "indic_shares": mix["packs"]["indic"],
               "shard_set_sha256": {split: shard_set_sha256(found) for split, found in infos.items()},
               "shards": rows}
    path = tmp / "b0_pools.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return B0(root, path, eval_texts, sha)


# -------------------------------------------------------------------------------------------------------------- targets


def test_constants_give_the_one_supply_threshold():
    assert arm_pools.arm_need() == NEED == capacity.required_pool_tokens(0.1 * 99_991_552)
    assert (arm_pools.ARM_FRACTION, arm_pools.POOL_MARGIN, arm_pools.RUN_TOKENS) == (0.10, 1.1, 99_991_552)


def test_arm_targets_sum_and_shares():
    shares = pools.indic_shares(ROOT / "experiments" / "E4" / "results" / "manifests" / "alpha0.3.corpus_manifest.json")
    targets = arm_pools.arm_targets(arms_table()["E6-sangraha-verified"], shares)
    assert set(targets) == {f"sangraha-verified.{lang}" for lang in INDIC}
    assert sum(targets.values()) >= NEED and sum(targets.values()) < NEED + 12
    assert targets["sangraha-verified.hi"] == math.ceil(0.11 * 99_991_552 * shares["hi"])

    pralekha = arm_pools.arm_targets(arms_table()["E6-pralekha"], shares)
    assert set(pralekha) == {f"pralekha.{lang}" for lang in INDIC if lang != "as"}
    assert sum(pralekha.values()) >= NEED
    assert pralekha["pralekha.hi"] == pytest.approx(NEED * shares["hi"] / (1 - shares["as"]), abs=2)


def test_arm_targets_of_single_and_natural_splits():
    table = arms_table()
    assert arm_pools.arm_targets(table["E6-supreme-court-judgments"], {"en": 1.0}) == {
        "supreme-court-judgments": NEED}
    natural = arm_pools.arm_targets(table["E6-sansad-debates"], {"en": 0.75, "hi": 0.25})
    assert set(natural) == {"sansad-debates.en", "sansad-debates.hi"}
    assert natural["sansad-debates.hi"] == pytest.approx(NEED / 4, abs=2)


# ------------------------------------------------------------------------------------------------------------------ mix


def test_mix_lanes_and_b0_packs(tmp_path, tiny_tokenizer):
    entry, other = arm("x"), arm("y")
    by_lang = {lang: docs("x", lang, texts(f"x{lang}", 120)) for lang in entry["languages"]}
    path = arm_pools.write_mix(entry, {"x.hi": 0.5, "x.bn": 0.3, "x.ta": 0.2}, tmp_path / "arms", b0_mix=B0_MIX)
    assert path == tmp_path / "arms" / "E6-x.yaml"
    mix = load_mix(path)
    b0 = load_mix(B0_MIX)
    assert mix.name == "E6-x" and mix.exact_lane == "indic"
    assert mix.lanes == {"english": 0.495, "code": 0.135, "math_stem": 0.135, "indic": 0.135, "e6.x": 0.10}
    assert math.fsum(mix.lanes.values()) == 1.0
    assert mix.packs == {"math_stem": b0.packs["math_stem"], "indic": b0.packs["indic"],
                         "e6.x": {"x.hi": 0.5, "x.bn": 0.3, "x.ta": 0.2}}

    base = make_b0(tmp_path, tiny_tokenizer)
    out = tmp_path / "e6"
    shards = build(entry, out, tiny_tokenizer, by_lang, run_tokens=40_000)
    shards += build(other, out, tiny_tokenizer,
                    {lang: docs("y", lang, texts(f"y{lang}", 120)) for lang in other["languages"]},
                    run_tokens=40_000)
    shards += discover_shards(base.root / "shards", "train", base.tokenizer_sha256)
    tokenizer = Tokenizer.from_file(str(tiny_tokenizer))
    sampler = MixtureSampler(shards, mix, seed=1, rows=16, seq_len=16, bos_id=tokenizer.token_to_id("<|pad|>"),
                             eos_id=tokenizer.token_to_id("<|endoftext|>"))
    totals: dict[str, int] = {}
    for _ in range(50):
        for lane, count in sampler.next_batch().lane_tokens.items():
            totals[lane] = totals.get(lane, 0) + count
    assert totals["e6.x"] / sum(totals.values()) == pytest.approx(0.10, abs=0.01)
    assert "e6.y" not in totals


def test_b0_order_unchanged_by_extra_packs(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer)
    b0_shards = discover_shards(base.root / "shards", "train", base.tokenizer_sha256)
    entry = arm("x")
    extra_shards = build(entry, tmp_path / "e6", tiny_tokenizer,
                         {lang: docs("x", lang, texts(f"x{lang}", 120)) for lang in entry["languages"]},
                         run_tokens=40_000)
    tokenizer = Tokenizer.from_file(str(tiny_tokenizer))
    ids = {"bos_id": tokenizer.token_to_id("<|pad|>"), "eos_id": tokenizer.token_to_id("<|endoftext|>")}
    alone, with_arm = (MixtureSampler(shards, load_mix(B0_MIX), seed=5, rows=8, seq_len=32, **ids)
                       for shards in (b0_shards, b0_shards + extra_shards))
    for _ in range(20):
        one, two = alone.next_batch(), with_arm.next_batch()
        for name in ("inputs", "targets", "seg"):
            np.testing.assert_array_equal(getattr(one, name), getattr(two, name))


# ------------------------------------------------------------------------------------------------------------ screening


def test_screen_against_eval_counts():
    held = text_of("held", 0, 100)
    other = text_of("other", 0, 100)
    holds_most = " ".join(other.split()[:65]) + " " + text_of("new", 0, 30)
    holds_little = " ".join(other.split()[:30]) + " " + text_of("new", 1, 60)
    items = {"copy": "  " + held.replace(" ", "\n"), "most": holds_most, "little": holds_little,
             "first": "a plain train document", "again": "a  plain train\ndocument"}
    kept, counts = arm_pools.screen_against_eval(items, [held, other])
    assert sorted(kept) == ["first", "little"]
    assert counts == {"exact": 1, "contained": 1, "fragment": 0, "duplicate": 1}


def test_arm_pool_disjoint_from_eval(tmp_path, tiny_tokenizer):
    eval_texts = [text_of("held", 0, 100), text_of("held", 1, 100)]
    planted_copy = eval_texts[0]
    planted_part = " ".join(eval_texts[1].split()[:65]) + " " + text_of("new", 0, 30)
    entry = arm("x", languages=["hi"])
    items = [planted_copy, planted_part, *texts("x", 80)]
    out = tmp_path / "e6"
    shards = build(entry, out, tiny_tokenizer, {"hi": docs("x", "hi", items)}, eval_texts=eval_texts,
                   shares={"hi": 1.0}, run_tokens=2_000)
    built = decoded(shards, tiny_tokenizer)
    assert planted_copy not in built and planted_part not in built
    assert not {pools.text_hash(t) for t in built} & {pools.text_hash(t) for t in eval_texts}
    assert record_of(out, entry)["screening"] == {"exact": 1, "contained": 1, "fragment": 0, "duplicate": 0}
    assert record_of(out, entry)["eval_intersection"] == 0


def test_sansad_is_screened_whole_then_cut_to_one_page_window(tmp_path, tiny_tokenizer):
    held = text_of("held", 0, 40)

    def pages(prefix):
        return "".join(f"<!-- page: {n} -->\n{text_of(f'{prefix}p{n}', 0, 8)}\n" for n in range(1, 7))

    contaminated = pages("bad") + held  # the eval text is in the last page, which a window may well not hold
    entry = arm("sansad-debates", split="natural", languages=["en", "hi"], fetch="hf_files")
    items = [(f"d{i}", text, "en" if i % 2 else "hi")
             for i, text in enumerate([contaminated, *(pages(f"d{i}") for i in range(60))])]
    out = tmp_path / "e6"
    shards = arm_pools.build_arm(entry, out, tiny_tokenizer, [held], draw=fake_draw({None: items}), run_tokens=3_000,
                                 page_limit=200)
    built = decoded(shards, tiny_tokenizer)
    assert record_of(out, entry)["screening"]["contained"] == 1
    assert built and all(len(text) <= 200 and "<!--" not in text for text in built)
    assert not any("badp" in text for text in built)
    assert {info.pack_id for info in shards} == {"sansad-debates.en", "sansad-debates.hi"}
    shares = record_of(out, entry)["shares"]
    assert sum(shares.values()) == pytest.approx(1.0)


def test_page_window():
    pages = [f"page {n} " + "x" * 30 for n in range(10)]
    text = "".join(f"<!-- page: {n} -->\n{page}\n" for n, page in enumerate(pages))
    window = arm_pools.page_window(text, "doc", limit=100)
    assert len(window) <= 100 and "<!--" not in window
    lines = window.split("\n")
    start = pages.index(lines[0])
    assert lines == pages[start : start + len(lines)] and len(lines) == 2  # whole consecutive pages, as many as fit
    assert window == arm_pools.page_window(text, "doc", limit=100)  # seeded
    starts = {arm_pools.page_window(text, f"doc{i}", limit=100).split("\n")[0] for i in range(50)}
    assert len(starts) > 3
    short = "<!-- page: 1 -->\nabc\n<!--page:2-->\ndef"
    assert arm_pools.page_window(short, "doc", limit=100) == "abc\ndef"
    assert arm_pools.page_window("word " * 100, "doc", limit=22) == "word word word word"  # one long page: cut at a space


# ------------------------------------------------------------------------------------------------------- short languages


def test_short_language_redistributes(tmp_path, tiny_tokenizer):
    """R-M4-5: a short language keeps all it can supply; only the unmet remainder goes to the others."""
    entry = arm("x")
    by_lang = {"hi": docs("x", "hi", texts("hi", 200)), "bn": docs("x", "bn", texts("bn", 200)),
               "ta": docs("x", "ta", texts("ta", 1))}
    out = tmp_path / "e6"
    shards = build(entry, out, tiny_tokenizer, by_lang)
    record = record_of(out, entry)
    by_pack = {info.pack_id: info for info in shards}
    assert set(by_pack) == {"x.hi", "x.bn", "x.ta"} and record["short_languages"] == ["ta"]
    supply = by_pack["x.ta"].token_count
    assert by_pack["x.ta"].doc_count == 1 and 0 < supply < 0.2 * 440  # all it has, under its share
    rest = 1 - supply / 440  # 440 = 1.1 x 10% of 4,000
    assert record["shares"] == pytest.approx({"x.hi": rest * 0.625, "x.bn": rest * 0.375, "x.ta": supply / 440})
    assert by_pack["x.hi"].token_count >= (440 - supply) * 0.625
    assert by_pack["x.bn"].token_count >= (440 - supply) * 0.375
    assert sum(info.token_count for info in shards) >= capacity.required_pool_tokens(400)
    assert record["status"] == "built"


def test_redistribution_caps_a_short_language_and_moves_only_the_remainder():
    entry = arm("x")
    shares = {"hi": 0.5, "bn": 0.3, "ta": 0.2}

    def split(**available):
        targets, kept, short = arm_pools.redistribute(entry, shares, available, run_tokens=4_000)
        assert sum(kept.values()) == pytest.approx(1.0 if targets else 0.0)
        return targets, short

    # need 440: hi 220, bn 132, ta 88. ta keeps 10; of the 430 left bn's 161.25 is over its 140, so it keeps 140
    assert split(hi=1000, bn=140, ta=10) == ({"hi": 290, "bn": 140, "ta": 10}, ["bn", "ta"])
    assert split(hi=1000, bn=165, ta=10) == ({"hi": 269, "bn": 162, "ta": 10}, ["ta"])
    assert split(hi=1000, bn=1000, ta=1000) == ({"hi": 220, "bn": 132, "ta": 88}, [])
    assert split(hi=1000, bn=1000, ta=0) == ({"hi": 275, "bn": 165}, ["ta"])  # nothing to keep: no pack
    assert split(hi=300, bn=100, ta=39) == ({}, ["hi", "bn", "ta"])  # 439 together: supply_limited
    assert split(hi=300, bn=100, ta=40) == ({"hi": 300, "bn": 100, "ta": 40}, ["bn", "ta"])  # exactly 440


@pytest.mark.parametrize(("name", "supply"), [("E6-pmindia", {"ur": 670_000}),
                                              ("E6-wikisource-indic", {"gu": 250_000, "pa": 800_000})])
def test_capped_languages_pass_the_capacity_rule(tmp_path, name, supply):
    """The named cases: each short language stays, its pool all it has, and the mix is short nowhere."""
    entry = arms_table()[name]
    shares = pools.indic_shares(ROOT / "experiments" / "E4" / "results" / "manifests" / "alpha0.3.corpus_manifest.json")
    available = {lang: supply.get(lang, 50_000_000) for lang in entry["languages"]}
    targets, kept, short = arm_pools.redistribute(entry, shares, available)
    assert set(short) == set(supply) and set(targets) == set(entry["languages"])
    assert all(targets[lang] == supply[lang] for lang in supply)
    assert sum(targets.values()) >= NEED
    packs = {arm_pools.pack_name(entry, lang): tokens for lang, tokens in targets.items()}
    mix = arm_pools.write_mix(entry, {arm_pools.pack_name(entry, lang): share for lang, share in kept.items()},
                              tmp_path, b0_mix=B0_MIX)
    b0 = json.loads((ROOT / "experiments" / "B0" / "results" / "pools.json").read_text(encoding="utf-8"))
    b0["shards"] += [{"split": "train", "name": pack, "lane": entry["lane"], "tokens": tokens}
                     for pack, tokens in packs.items()]
    path = tmp_path / "pools.json"
    path.write_text(json.dumps(b0), encoding="utf-8")
    report = capacity.capacity_report(mix, path, tokens=arm_pools.RUN_TOKENS)
    capacity.refuse_short(report)
    rows = {row["pack"]: row for row in report}
    for lang in supply:
        assert rows[arm_pools.pack_name(entry, lang)]["fill"] == pytest.approx(1 / 1.1, abs=1e-6)


def test_supply_limited_arm_gets_no_mix(tmp_path, tiny_tokenizer):
    entry = arm("x")
    out = tmp_path / "e6"
    (out / "shards" / "train").mkdir(parents=True)
    stale = write_shard([("d", "stale")], tiny_tokenizer, out / "shards" / "train" / "x.hi", pack_id="x.hi",
                        lane="e6.x", split="train", source_id="x", lang="hi")
    by_lang = {lang: docs("x", lang, texts(lang, 1)) for lang in entry["languages"]}
    assert build(entry, out, tiny_tokenizer, by_lang) == []
    record = record_of(out, entry)
    assert (record["status"], record["shares"], record["rows"]) == ("supply_limited", {}, [])
    assert 0 < record["available_tokens"] < 440
    assert not stale.stem.with_name("x.hi.bin").exists()
    mixes = tmp_path / "arms"
    mixes.mkdir()
    (mixes / "E6-x.yaml").write_text("stale", encoding="utf-8")
    assert arm_pools.mix_of_record(entry, record, mixes, b0_mix=B0_MIX) is None
    assert not (mixes / "E6-x.yaml").exists()


def test_a_capped_sample_is_drawn_again_not_taken_for_a_short_language(tmp_path, tiny_tokenizer):
    entry = arm("x", languages=["hi"])
    everything = docs("x", "hi", texts("hi", 200))
    asked: list[int] = []

    def draw(lang, max_chars):
        asked.append(max_chars)
        few = everything[:2] if len(asked) < 3 else everything
        return arm_pools.Draw(docs=few, capped=len(asked) < 3, short_by_chars=0, record={})

    shards = arm_pools.build_arm(entry, tmp_path / "e6", tiny_tokenizer, [], draw=draw, run_tokens=4_000,
                                 shares={"hi": 1.0})
    assert [info.pack_id for info in shards] == ["x.hi"]
    assert asked == [asked[0], 2 * asked[0], 4 * asked[0]]
    assert record_of(tmp_path / "e6", entry)["short_languages"] == []


def test_a_sample_that_stays_capped_is_an_error(tmp_path, tiny_tokenizer):
    entry = arm("x", languages=["hi"])
    with pytest.raises(RuntimeError, match="still cut at max_chars"):
        build(entry, tmp_path / "e6", tiny_tokenizer, {"hi": docs("x", "hi", texts("hi", 2))},
              shares={"hi": 1.0}, capped=True)


def test_a_short_fetch_is_refused_unless_the_arm_is_supply_limited(tmp_path, tiny_tokenizer):
    entry = arm("hplt-3", languages=["hi"], fetch="hplt")
    out = tmp_path / "e6"
    with pytest.raises(ValueError, match="short_by_chars"):
        build(entry, out, tiny_tokenizer, {"hi": docs("hplt-3", "hi", texts("hi", 200))}, shares={"hi": 1.0},
              short_by_chars=7)
    assert not list(out.rglob("*.bin")) and not (out / "records" / "E6-hplt-3.json").exists()
    assert build(entry, out, tiny_tokenizer, {"hi": docs("hplt-3", "hi", texts("hi", 1))}, shares={"hi": 1.0},
                 short_by_chars=7) == []
    record = record_of(out, entry)
    assert (record["status"], record["short_by_chars"]) == ("supply_limited", 7)


def test_pool_records_words_and_sources(tmp_path, tiny_tokenizer):
    entry = arm("x", languages=["hi"], status="amber")
    out = tmp_path / "e6"
    (shard,) = build(entry, out, tiny_tokenizer, {"hi": docs("x", "hi", texts("hi", 200))}, shares={"hi": 1.0})
    (row,) = record_of(out, entry)["rows"]
    assert row["words"] == 12 * shard.doc_count == sum(len(t.split()) for t in decoded([shard], tiny_tokenizer))
    assert (row["name"], row["lane"], row["tokens"], row["docs"]) == ("x.hi", "e6.x", shard.token_count,
                                                                       shard.doc_count)
    assert (row["licence"], row["status"], row["research_only"]) == ("CC0-1.0", "amber", False)
    assert row["manifest_sha256"] == shard.manifest_sha256 and row["path"] == "shards/train/x.hi"
    assert row["bytes"] == 2 * shard.token_count and row["sources"][0]["sha256"] == "0" * 64


def test_the_pool_is_a_seeded_sample_of_the_draw_not_its_start(tmp_path, tiny_tokenizer):
    """HPLT's draw is shard after shard: taking its start would leave the last quality bins out."""
    entry = arm("x", languages=["hi"])
    items = texts("hi", 200)
    (shard,) = build(entry, tmp_path / "a", tiny_tokenizer, {"hi": docs("x", "hi", items)}, shares={"hi": 1.0})
    taken = decoded([shard], tiny_tokenizer)
    assert taken != items[: len(taken)] and set(taken) <= set(items)
    (again,) = build(entry, tmp_path / "b", tiny_tokenizer, {"hi": docs("x", "hi", items)}, shares={"hi": 1.0})
    assert again.manifest_sha256 == shard.manifest_sha256


def test_free_disk_is_required(tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(100, 0, 14 * 2**30))
    with pytest.raises(RuntimeError, match="15 GiB"):
        arm_pools.require_free_disk(tmp_path / "not" / "there")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(100, 0, 16 * 2**30))
    arm_pools.require_free_disk(tmp_path)


# -------------------------------------------------------------------------------------------------------------- summary


def test_e6_summary_keeps_b0_entries_verbatim(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    out = tmp_path / "e6"
    built, short = arm("x"), arm("y")
    build(built, out, tiny_tokenizer, {lang: docs("x", lang, texts(f"x{lang}", 200)) for lang in built["languages"]},
          eval_texts=base.eval_texts)
    build(short, out, tiny_tokenizer, {lang: docs("y", lang, texts(f"y{lang}", 1)) for lang in short["languages"]})
    records = [record_of(out, built), record_of(out, short)]
    path = tmp_path / "results" / "pools.json"
    summary = arm_pools.e6_summary(base.pools, records, path)
    b0 = json.loads(base.pools.read_text(encoding="utf-8"))
    assert summary == json.loads(path.read_text(encoding="utf-8"))
    assert summary["shards"][: len(b0["shards"])] == b0["shards"]
    assert [row["name"] for row in summary["shards"][len(b0["shards"]) :]] == ["x.hi", "x.bn", "x.ta"]
    assert summary["setup"]["tokenizer_sha256"] == base.tokenizer_sha256
    assert summary["shard_set_sha256"]["eval"] == b0["shard_set_sha256"]["eval"]
    assert summary["train_eval_intersection"] == 0
    assert [(a["id"], a["status"]) for a in summary["arms"]] == [("E6-x", "built"), ("E6-y", "supply_limited")]
    assert "rows" not in summary["arms"][0] and summary["arms"][1]["available_tokens"] > 0
    assert str(tmp_path) not in path.read_text(encoding="utf-8")

    arm_pools.copy_b0(base.root, base.pools, out)
    train = discover_shards(out / "shards", "train", base.tokenizer_sha256)
    assert shard_set_sha256(train) == summary["shard_set_sha256"]["train"]
    mix = arm_pools.mix_of_record(built, records[0], tmp_path / "arms", b0_mix=B0_MIX)
    inputs = kaggle.load_inputs(out, pools=path, tokenizer=tiny_tokenizer)
    assert kaggle.verify_inputs(inputs, [mix])["train_shards"] == len(train)
    assert arm_pools.check(out, path, tiny_tokenizer, [mix]) == 0


def test_check_finds_a_train_document_that_holds_eval_text(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    out = tmp_path / "e6"
    entry = arm("x", languages=["hi"])
    leak = base.eval_texts[0]
    build(entry, out, tiny_tokenizer, {"hi": docs("x", "hi", [leak])}, shares={"hi": 1.0})
    record = record_of(out, entry)  # built without the screen: eval_texts was empty
    path = tmp_path / "pools.json"
    arm_pools.e6_summary(base.pools, [record], path)
    arm_pools.copy_b0(base.root, base.pools, out)
    assert arm_pools.check(out, path, tiny_tokenizer, []) == 1


def test_e6_summary_refuses_another_tokenizer(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    record = {"id": "E6-x", "status": "built", "tokenizer_sha256": "f" * 64, "rows": [], "eval_intersection": 0}
    with pytest.raises(ValueError, match="tokenizer"):
        arm_pools.e6_summary(base.pools, [record], tmp_path / "pools.json")


# ---------------------------------------------------------------------------------------------------------------- draws


def source(source_id: str, sample: dict, hf_id="org/x") -> Source:
    return Source(id=source_id, name="n", url="https://example.org", hf_id=hf_id, licence="CC0-1.0", gated="no",
                  origin="human", stages=("PT",), status="green", reason="r", course_ref=None, languages=("hi",),
                  sample=sample)


def write_fake(folder: Path, stem: str, items: list[tuple], manifest: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.parquet"
    pq.write_table(pa.table({"doc_id": [i[0] for i in items], "text": [i[1] for i in items],
                             "source_id": ["x"] * len(items), "lang": [i[2] for i in items]}), path)
    manifest = {**manifest, "sha256": pools._file_sha256(path), "created_utc": "now"}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_draw_samples_a_language_once(tmp_path, monkeypatch):
    calls = []

    def sample(src, folder, *, lang, max_chars, seed):
        calls.append((lang, max_chars))
        return write_fake(folder, f"x.{lang}", [("a", "t", lang)],
                          {"revision": "a" * 40, "max_chars": max_chars, "seed": seed, "capped": True,
                           "shuffle_buffer": 10_000})

    monkeypatch.setattr(arm_pools, "sample_source", sample)
    draw = arm_pools.drawer(arm("x"), source("x", {"revision": "a" * 40}), tmp_path)
    first = draw("hi", 100)
    assert (first.docs, first.capped, first.short_by_chars) == ([("a", "t", "hi")], True, 0)
    assert "created_utc" not in first.record and first.record["max_chars"] == 100
    draw("hi", 100)
    draw("hi", 50)  # a larger sample that is on disk is used: an earlier run had to draw again
    assert calls == [("hi", 100)]
    draw("hi", 200)
    assert calls == [("hi", 100), ("hi", 200)]


def test_draw_labels_a_one_language_source(tmp_path, monkeypatch):
    def sample(src, folder, *, lang, max_chars, seed):
        return write_fake(folder, "x", [("a", "t", None)], {"revision": "a" * 40, "max_chars": max_chars,
                                                             "seed": seed, "capped": False})

    monkeypatch.setattr(arm_pools, "sample_source", sample)
    entry = arm("x", split="single", languages=["en"])
    assert arm_pools.drawer(entry, source("x", {"revision": "a" * 40}), tmp_path)(None, 9).docs == [("a", "t", "en")]


def test_draw_goes_through_the_file_subset_for_sansad(tmp_path, monkeypatch):
    seen = {}

    def subset(src, folder, *, files, lang, max_chars, seed):
        seen.update(files=files, lang=lang, max_chars=max_chars)
        return write_fake(folder, "sansad-debates", [("a", "t", "hi")],
                          {"revision": "a" * 40, "max_chars": max_chars, "seed": seed, "capped": False})

    monkeypatch.setattr(extra, "hf_file_subset", subset)
    entry = arm("sansad-debates", split="natural", languages=["en", "hi"], fetch="hf_files")
    block = {"revision": "a" * 40, "files": 8, "data_files": "parquet/*.parquet"}
    arm_pools.drawer(entry, source("sansad-debates", block), tmp_path)(None, 1000)
    assert seen == {"files": 8, "lang": None, "max_chars": 1000}


# a file that ran out and was made up by another is recorded, not short
@pytest.mark.parametrize(("top", "shard", "capped", "short"), [(0, 0, True, 0), (5, 2, False, 5), (0, 3, True, 0)])
def test_draw_reads_hplts_shortfall(tmp_path, monkeypatch, top, shard, capped, short):
    def hplt(code, folder, *, max_chars, seed):
        assert code == "hin_Deva"
        return write_fake(folder, "hplt-3.hi", [("a", "t", "hi")],
                          {"max_chars": max_chars, "seed": seed, "short_by_chars": top,
                           "shards": [{"short_by_chars": shard, "tries": 2}, {"short_by_chars": 0, "tries": 1}]})

    monkeypatch.setattr(extra, "hplt_sample", hplt)
    entry = arm("hplt-3", languages=["hi"], fetch="hplt")
    draw = arm_pools.drawer(entry, source("hplt-3", {"lang_codes": {"hi": "hin_Deva"}}, None), tmp_path)("hi", 10)
    assert (draw.capped, draw.short_by_chars) == (capped, short)


def test_draw_downloads_pmindia_once_and_records_its_sha256(tmp_path, monkeypatch):
    served = tmp_path / "served"
    served.mkdir()
    tsv = served / "pmindia.v1.hi-en.tsv"
    tsv.write_text("".join(f"english {i}\tहिन्दी {i}\n" for i in range(40)), encoding="utf-8")
    entry = arm("pmindia", split="pairs", languages=["hi"], fetch="pmindia")
    block = {"data_files": str(served / "pmindia.v1.{lang}-en.tsv"), "lang_codes": {"hi": "hi"}}
    draw = arm_pools.drawer(entry, source("pmindia", block, None), tmp_path / "out")
    drawn = draw("hi", 1)
    assert len(drawn.docs) == 2 and {lang for _, _, lang in drawn.docs} == {"hi"} and not drawn.capped
    assert drawn.record["sha256"] == pools._file_sha256(tsv) and drawn.record["bytes"] == tsv.stat().st_size
    monkeypatch.setattr(extra, "fetch_bounded", lambda *a, **k: pytest.fail("downloaded again"))
    assert draw("hi", 1).docs == drawn.docs


def test_draw_builds_indian_english_without_e5s_ids(tmp_path, monkeypatch):
    seen = {}

    def indian(folder, *, exclude_ids, tokens):
        seen.update(exclude_ids=exclude_ids, tokens=tokens)
        return write_fake(folder, "indian-english-slice.en", [("a", "t", "en")],
                          {"tokens_wanted": tokens, "short_by_chars": 0})

    monkeypatch.setattr(extra, "indian_english_docs", indian)
    monkeypatch.setattr(extra, "e5_english_ids", lambda slices, spare: {"e5"})
    entry = arm("indian-english-slice", split="single", languages=["en"], fetch="indian_english")
    draw = arm_pools.drawer(entry, source("indian-english-slice", None, None), tmp_path)(None, 4050)
    assert seen == {"exclude_ids": {"e5"}, "tokens": 1000}
    assert draw.capped and draw.short_by_chars == 0


def test_every_included_arm_has_a_draw_size():
    registry = {s.id: s for s in load_registry(ROOT / "atlas" / "sources.yaml")}
    shares = pools.indic_shares(ROOT / "experiments" / "E4" / "results" / "manifests" / "alpha0.3.corpus_manifest.json")
    for entry in arms_table().values():
        if entry["included"]:
            sizes = arm_pools.draw_sizes(entry, shares)
            assert entry["source"] in registry and sizes and all(size > 0 for size in sizes.values())
    table = arms_table()
    assert arm_pools.draw_sizes(table["E6-sansad-debates"], shares)[None] == math.ceil(NEED * 4.5 * 1.5 * 8)
    assert arm_pools.draw_sizes(table["E6-supreme-court-judgments"], shares)[None] == math.ceil(NEED * 4.5 * 1.5)
    assert set(arm_pools.draw_sizes(table["E6-pmindia"], shares)) == set(INDIC)


def test_cli_lists_the_included_arms(capsys):
    assert arm_pools.main(["--list", "--arms", str(ARMS)]) == 0
    listed = capsys.readouterr().out.split()
    assert len(listed) == 15 and "E6-nptel" not in listed


def test_a_short_hplt_sample_is_drawn_again_on_a_rerun(tmp_path, monkeypatch):
    """A cut stream is transient: the sample it left must not be read from disk for ever."""
    calls = []

    def hplt(code, folder, *, max_chars, seed):
        calls.append(max_chars)
        short = 4 if len(calls) == 1 else 0
        return write_fake(folder, "hplt-3.hi", [("a", "t", "hi")],
                          {"max_chars": max_chars, "seed": seed, "short_by_chars": short, "shards": [],
                           "map_sha256": extra.HPLT_MAP_SHA256[code], "files_wanted": extra.HPLT_SHARDS})

    monkeypatch.setattr(extra, "hplt_sample", hplt)
    entry = arm("hplt-3", languages=["hi"], fetch="hplt")
    draw = arm_pools.drawer(entry, source("hplt-3", {"lang_codes": {"hi": "hin_Deva"}}, None), tmp_path)
    assert [draw("hi", 10).short_by_chars for _ in range(3)] == [4, 0, 0]
    assert calls == [10, 10]


def test_the_hplt_sample_is_reused_only_with_the_same_map_and_file_count(tmp_path, monkeypatch):
    calls = []

    def hplt(code, folder, *, max_chars, seed):
        calls.append(max_chars)
        return write_fake(folder, "hplt-3.hi", [("a", "t", "hi")],
                          {"max_chars": max_chars, "seed": seed, "short_by_chars": 0, "shards": [],
                           "map_sha256": extra.HPLT_MAP_SHA256[code], "files_wanted": extra.HPLT_SHARDS})

    monkeypatch.setattr(extra, "hplt_sample", hplt)
    entry = arm("hplt-3", languages=["hi"], fetch="hplt")
    draw = arm_pools.drawer(entry, source("hplt-3", {"lang_codes": {"hi": "hin_Deva"}}, None), tmp_path)
    draw("hi", 10)
    draw("hi", 10)
    assert len(calls) == 1
    monkeypatch.setitem(extra.HPLT_MAP_SHA256, "hin_Deva", "f" * 64)  # the pinned map changed
    draw("hi", 10)
    assert len(calls) == 2
    monkeypatch.setattr(extra, "HPLT_SHARDS", 4)
    draw("hi", 10)
    draw("hi", 10)
    assert len(calls) == 3


def test_an_hplt_sample_with_a_short_file_never_read_twice_is_drawn_again(tmp_path, monkeypatch):
    """A sample written before R-M4-13 does not say whether its short file was cut."""
    calls = []

    def hplt(code, folder, *, max_chars, seed):
        calls.append(max_chars)
        shard = {"short_by_chars": 9} if len(calls) == 1 else {"short_by_chars": 9, "tries": 2}
        return write_fake(folder, "hplt-3.hi", [("a", "t", "hi")],
                          {"max_chars": max_chars, "seed": seed, "short_by_chars": 0, "shards": [shard],
                           "map_sha256": extra.HPLT_MAP_SHA256[code], "files_wanted": extra.HPLT_SHARDS})

    monkeypatch.setattr(extra, "hplt_sample", hplt)
    entry = arm("hplt-3", languages=["hi"], fetch="hplt")
    draw = arm_pools.drawer(entry, source("hplt-3", {"lang_codes": {"hi": "hin_Deva"}}, None), tmp_path)
    for _ in range(3):
        draw("hi", 10)
    assert calls == [10, 10]


@pytest.mark.parametrize("name", ["E6-pralekha", "E6-wikisource-indic", "E6-supreme-court-judgments"])
def test_pools_at_their_targets_pass_the_capacity_rule_with_b0(tmp_path, name):
    """B0's committed pools and an arm's pools of exactly its targets: the arm's mix wraps and is short nowhere."""
    entry = arms_table()[name]
    shares = ({"en": 1.0} if entry["split"] == "single" else
              pools.indic_shares(ROOT / "experiments" / "E4" / "results" / "manifests" / "alpha0.3.corpus_manifest.json"))
    packs = arm_pools.arm_targets(entry, shares)
    b0 = json.loads((ROOT / "experiments" / "B0" / "results" / "pools.json").read_text(encoding="utf-8"))
    b0["shards"] += [{"split": "train", "name": pack, "lane": entry["lane"], "tokens": target}
                     for pack, target in packs.items()]
    path = tmp_path / "pools.json"
    path.write_text(json.dumps(b0), encoding="utf-8")
    # the mix weights are the shares themselves, as build_arm records them
    total = sum(shares[lang] for lang in entry["languages"])
    mix = arm_pools.write_mix(entry, {arm_pools.pack_name(entry, lang): shares[lang] / total
                                      for lang in entry["languages"]}, tmp_path, b0_mix=B0_MIX)
    report = capacity.capacity_report(mix, path, tokens=arm_pools.RUN_TOKENS)
    capacity.refuse_short(report)
    assert sum(row["draw"] for row in report if row["pack"] in packs) == pytest.approx(9_999_155.2)


def test_sansad_without_any_page_anchor_is_refused(tmp_path, tiny_tokenizer):
    """Anchors in another form would leave every window at its document's start, markup and all."""
    entry = arm("sansad-debates", split="natural", languages=["en"], fetch="hf_files")
    items = docs("sansad-debates", "en", [f"[page {i}] {text_of('d', i)}" for i in range(40)])
    with pytest.raises(ValueError, match="page anchor"):
        arm_pools.build_arm(entry, tmp_path / "e6", tiny_tokenizer, [], draw=fake_draw({None: items}),
                            run_tokens=1_000)
    assert not list((tmp_path / "e6").rglob("*.bin"))


# ------------------------------------------------------------------------------------------- fragments, near duplicates


def test_a_fragment_of_an_eval_document_is_dropped():
    """R-M4-6: a train document most of whose own shingles lie in one eval document."""
    held = text_of("held", 0, 200)
    words = held.split()
    inside = " ".join(words[10:40])  # wholly inside, and only a small part of the eval document
    mostly = " ".join(words[50:80]) + " " + text_of("new", 0, 15)
    little = " ".join(words[90:110]) + " " + text_of("new", 1, 60)
    kept, counts = arm_pools.screen_against_eval({"inside": inside, "mostly": mostly, "little": little}, [held])
    assert list(kept) == ["little"]
    assert counts == {"exact": 0, "contained": 0, "fragment": 2, "duplicate": 0}


def test_build_and_check_drop_fragments(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    fragment = " ".join(base.eval_texts[0].split()[:30])
    entry = arm("x", languages=["hi"])
    items = docs("x", "hi", [fragment, *texts("hi", 60)])
    out = tmp_path / "e6"
    shards = build(entry, out, tiny_tokenizer, {"hi": items}, eval_texts=base.eval_texts, shares={"hi": 1.0},
                   run_tokens=40_000)
    assert fragment not in decoded(shards, tiny_tokenizer)
    assert record_of(out, entry)["screening"]["fragment"] == 1

    leaky = tmp_path / "leaky"
    build(entry, leaky, tiny_tokenizer, {"hi": docs("x", "hi", [fragment])}, shares={"hi": 1.0}, run_tokens=100)
    path = tmp_path / "pools.json"
    arm_pools.e6_summary(base.pools, [record_of(leaky, entry)], path)
    arm_pools.copy_b0(base.root, base.pools, leaky)
    assert arm_pools.check(leaky, path, tiny_tokenizer, []) == 1


def near_twins() -> list[str]:
    """Two texts that differ in one word of 100."""
    words = text_of("twin", 0, 100).split()
    return [" ".join(words), " ".join([*words[:50], "changed", *words[51:]])]


def test_only_the_arms_that_promise_it_screen_near_duplicates():
    screened = [a["id"] for a in arm_pools.load_arms(ARMS) if arm_pools.screens_near_duplicates(a)]
    assert screened == ["E6-wikipedia"]
    assert arm_pools.screens_near_duplicates({**arm("y"), "reason": "Screen near\nduplicates."})
    assert not arm_pools.screens_near_duplicates({**arm("y"), "reason": "Screen exact duplicates."})


@pytest.mark.parametrize(("source_id", "near"), [("wikipedia", True), ("x", False)])
def test_near_duplicates_inside_the_pool(tmp_path, tiny_tokenizer, source_id, near):
    entry = arms_table()["E6-wikipedia"] if near else arm("x")
    entry = {**entry, "languages": ["hi", "bn"]}
    first, second = near_twins()
    by_lang = {"hi": docs(source_id, "hi", [first]), "bn": docs(source_id, "bn", [second])}
    out = tmp_path / "e6"
    shards = build(entry, out, tiny_tokenizer, by_lang, run_tokens=1_000, shares={"hi": 0.5, "bn": 0.5})
    screening = record_of(out, entry)["screening"]
    if near:  # across the arm's languages: the pool is one
        assert decoded(shards, tiny_tokenizer) == [first] and screening["near_duplicate"] == 1
    else:
        assert sorted(decoded(shards, tiny_tokenizer)) == sorted([first, second])
        assert "near_duplicate" not in screening


# ----------------------------------------------------------------------------------------------------------- the guards


def test_every_window_is_screened_not_only_the_whole_document(tmp_path, tiny_tokenizer):
    """Each page is a fifth of another eval document: the whole document passes, any window of one page does not."""
    evals = [text_of("held", i, 200) for i in range(6)]
    doc = "".join(f"<!-- page: {i} -->\n{' '.join(text.split()[:40])}\n" for i, text in enumerate(evals))
    kept, _ = arm_pools.screen_against_eval({"d": doc}, evals)
    assert list(kept) == ["d"]
    entry = arm("sansad-debates", split="natural", languages=["en"], fetch="hf_files")
    clean = [f"<!-- page: 1 -->\n{text_of('clean', i)}" for i in range(30)]
    out = tmp_path / "e6"
    limit = max(len(" ".join(text.split()[:40])) for text in evals)  # a window holds one page
    shards = arm_pools.build_arm(entry, out, tiny_tokenizer, evals, run_tokens=1_000, page_limit=limit,
                                 draw=fake_draw({None: docs("sansad-debates", "en", [doc, *clean])}))
    assert all("held" not in text for text in decoded(shards, tiny_tokenizer))
    assert record_of(out, entry)["screening"]["fragment"] == 1


def test_built_shards_that_hold_eval_text_are_refused_and_removed(tmp_path, tiny_tokenizer, monkeypatch):
    """The last guard, on what was written: here the decoding is made to give back an eval document."""
    held = text_of("held", 0, 50)
    monkeypatch.setattr(pools, "shard_texts", lambda shards, tokenizer: iter([held]))
    entry = arm("x", languages=["hi"])
    out = tmp_path / "e6"
    with pytest.raises(RuntimeError, match="hold eval text"):
        build(entry, out, tiny_tokenizer, {"hi": docs("x", "hi", texts("hi", 100))}, eval_texts=[held],
              shares={"hi": 1.0})
    assert not list(out.rglob("*.bin")) and not (out / "records" / "E6-x.json").exists()


def test_the_build_and_the_copy_stop_on_a_full_disk(tmp_path, tiny_tokenizer, monkeypatch):
    base = make_b0(tmp_path, tiny_tokenizer, count=5)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(100, 0, 14 * 2**30))
    with pytest.raises(RuntimeError, match="15 GiB"):
        arm_pools.build_arm(arm("x", languages=["hi"]), tmp_path / "e6", tiny_tokenizer, [], shares={"hi": 1.0},
                            draw=lambda *a: pytest.fail("drawn on a full disk"), run_tokens=1_000)
    with pytest.raises(RuntimeError, match="15 GiB"):
        arm_pools.copy_b0(base.root, base.pools, tmp_path / "e6")
    assert not list((tmp_path / "e6").rglob("*.bin"))


def test_a_short_indian_english_sample_says_what_to_change(tmp_path, tiny_tokenizer):
    """The kept sample is keyed on its settings: nothing has to be deleted."""
    entry = arm("indian-english-slice", split="single", languages=["en"], fetch="indian_english")
    with pytest.raises(ValueError, match="short_by_chars") as refused:
        build(entry, tmp_path / "e6", tiny_tokenizer, {None: docs("fineweb", "en", texts("en", 100))},
              run_tokens=1_000, short_by_chars=9)
    message = str(refused.value)
    assert "raise INDIAN_ENGLISH_MAX_BYTES" in message and "drawn again" in message and "delete" not in message


# ------------------------------------------------------------------------------------------------------- cached samples


def test_the_indian_english_sample_is_reused_only_with_the_same_settings(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "repo" / "sample"
    folder.mkdir(parents=True)
    for i in range(8):
        pq.write_table(pa.table({"text": [f"page {i} {j}" for j in range(4)],
                                 "url": [f"https://s{j}.co.in/{i}" for j in range(4)]}), folder / f"{i:03d}.parquet")
    block = {**extra.FINEWEB, "files": "sample/*.parquet", "root": str(tmp_path / "repo")}
    real, calls, ids = extra.indian_english_docs, [], {"e5"}

    def indian(out, *, exclude_ids, tokens):
        calls.append(tokens)
        return real(out, exclude_ids=exclude_ids, tokens=tokens, block={**block, "revision": extra.FINEWEB["revision"]},
                    seed=extra.INDIAN_ENGLISH_SEED, max_bytes=extra.INDIAN_ENGLISH_MAX_BYTES)

    monkeypatch.setattr(extra, "indian_english_docs", indian)
    monkeypatch.setattr(extra, "e5_english_ids", lambda slices, spare: set(ids))
    entry = arm("indian-english-slice", split="single", languages=["en"], fetch="indian_english")
    draw = arm_pools.drawer(entry, source("indian-english-slice", None, None), tmp_path / "out")
    first = draw(None, 4050)
    assert first.record["exclude_ids_sha256"] == extra.ids_sha256({"e5"})
    draw(None, 4050)
    assert calls == [1000]
    draw(None, 8100)  # a draw again, twice as large, which a rerun then reads
    draw(None, 4050)
    assert calls == [1000, 2000]
    draw(None, 3000)  # not a size a draw again of this one could have left
    assert calls[-1] == 741 and len(calls) == 3
    for name, change in [("e5 ids", lambda: ids.add("another")),
                         ("max_bytes", lambda: monkeypatch.setattr(extra, "INDIAN_ENGLISH_MAX_BYTES", 10**9)),
                         ("seed", lambda: monkeypatch.setattr(extra, "INDIAN_ENGLISH_SEED", 7)),
                         ("revision", lambda: monkeypatch.setitem(extra.FINEWEB, "revision", "c" * 40))]:
        before = len(calls)
        change()
        draw(None, 3000)
        assert len(calls) == before + 1, name
    assert "drawing again" in capsys.readouterr().out


def test_the_file_subset_sample_is_reused_only_with_the_same_settings(tmp_path, monkeypatch):
    for i in range(10):
        pq.write_table(pa.table({"text": [f"file {i} row {j}" for j in range(3)], "language": ["en", "hi", "en"]}),
                       tmp_path / f"{i}.parquet")
    monkeypatch.setattr(extra, "_repo_files", lambda *a, **k: [f"{i}.parquet" for i in range(10)])
    monkeypatch.setattr(extra, "_file_path", lambda hf_id, revision, name, root=None: str(tmp_path / name))
    real, calls = extra.hf_file_subset, []

    def subset(src, out, **kwargs):
        calls.append(kwargs)
        return real(src, out, **kwargs)

    monkeypatch.setattr(extra, "hf_file_subset", subset)
    entry = arm("sansad-debates", split="natural", languages=["en", "hi"], fetch="hf_files")
    block = {"revision": "a" * 40, "files": 3, "data_files": "parquet/*.parquet", "text_field": "text",
             "lang_field": "language"}

    def draw(max_chars=1000, seed=1234, **changes):
        src = source("sansad-debates", {**block, **changes})
        return arm_pools.drawer(entry, src, tmp_path / "out", seed=seed)(None, max_chars)

    draw()
    draw()
    assert len(calls) == 1
    for name, settings in [("files", {"files": 4}), ("revision", {"revision": "b" * 40}), ("seed", {"seed": 5}),
                           ("data_files", {"data_files": "parquet/a*.parquet"}), ("max_chars", {"max_chars": 2000}),
                           ("smaller, not a half", {"max_chars": 700})]:
        draw()  # back to the block's own sample
        before = len(calls)
        draw(**settings)
        assert len(calls) == before + 1, name


# ------------------------------------------------------------------------------------------------------- letters by script


def test_pack_scripts_counts_the_documents_outside_their_language(tmp_path, tiny_tokenizer):
    english = "the court held that the appeal is dismissed with costs"
    hindi = "न्यायालय ने अपील खारिज कर दी"
    shard = write_shard([("a", english), ("b", hindi), ("c", english + " " + english)], tiny_tokenizer,
                        tmp_path / "x", pack_id="x", lane="e6.x", split="train", source_id="x", lang="en")
    found = arm_pools.pack_scripts(shard, tiny_tokenizer)
    assert (found["expected"], found["docs"], found["docs_under_half"]) == ("Latin", 3, 1)
    assert found["chars_under_half"] == pytest.approx(len(hindi) / (len(hindi) + 3 * len(english) + 1))
    assert list(found["letters"])[:2] == ["Latin", "Devanagari"] and sum(found["letters"].values()) <= 1.0 + 1e-9
    hindi_pack = write_shard([("b", hindi)], tiny_tokenizer, tmp_path / "x.hi", pack_id="x.hi", lane="e6.x",
                             split="train", source_id="x", lang="hi")
    assert arm_pools.pack_scripts(hindi_pack, tiny_tokenizer)["docs_under_half"] == 0


# ------------------------------------------------------------------------------------ the declared script (R-M4-14)


def court(languages=("en",)) -> dict:
    return arm("supreme-court-judgments", split="single", languages=list(languages))


def latin_and_devanagari(i: int, latin_words: int, hindi_words: int) -> str:
    english = [word for k in range(latin_words) for word in ([f"court{i}w{k}", "the"] if k % 4 == 0 else [f"court{i}w{k}"])]
    return " ".join([*english, *(["न्यायालय"] * hindi_words)])


def test_only_documents_in_the_declared_script_are_kept(tmp_path, tiny_tokenizer):
    english = [latin_and_devanagari(i, 40, 0) for i in range(30)]
    nearly = latin_and_devanagari(100, 60, 1)  # over 95% Latin letters
    mixed = latin_and_devanagari(101, 30, 8)  # under
    hindi = "न्यायालय ने अपील खारिज कर दी " * 10
    held = "यह निर्णय " * 20  # an eval text: dropped for its script before the screen sees it
    items = docs("supreme-court-judgments", "en", [*english, nearly, mixed, hindi, held, "1234 5678"])
    entry = court()
    out = tmp_path / "e6"
    (shard,) = arm_pools.build_arm(entry, out, tiny_tokenizer, [held], draw=fake_draw({None: items}), run_tokens=8_000)
    built = decoded([shard], tiny_tokenizer)
    assert set(built) <= {*english, nearly}
    record = record_of(out, entry)
    assert record["screening"] == {"wrong_script": 4, "garbled": 0, "exact": 0, "contained": 0, "fragment": 0,
                                   "duplicate": 0}
    assert record["sampled_docs"] == len(items) and record["status"] == "built"
    assert record["available_tokens"] == sum(len(e.ids) + 1 for e in Tokenizer.from_file(
        str(tiny_tokenizer)).encode_batch_fast([*english, nearly], add_special_tokens=False))


def test_other_arms_are_not_filtered_by_script(tmp_path, tiny_tokenizer):
    entry = arm("x", split="single", languages=["en"])
    out = tmp_path / "e6"
    build(entry, out, tiny_tokenizer, {None: docs("x", "en", ["न्यायालय ने अपील खारिज कर दी"] * 1 + texts("x", 80))},
          run_tokens=1_000)
    assert "wrong_script" not in record_of(out, entry)["screening"]


def test_the_filter_counts_before_the_target_so_a_capped_sample_is_drawn_again(tmp_path, tiny_tokenizer):
    """The first draw holds enough tokens, but not enough of them in the declared script."""
    hindi = ["न्यायालय ने अपील खारिज कर दी " * 30 + str(i) for i in range(40)]
    english = [latin_and_devanagari(i, 40, 0) for i in range(40)]
    asked: list[int] = []

    def draw(lang, max_chars):
        asked.append(max_chars)
        items = [*hindi, *english[:2]] if len(asked) == 1 else [*hindi, *english]
        return arm_pools.Draw(docs=docs("supreme-court-judgments", "en", items), capped=True, short_by_chars=0,
                              record={})

    shards = arm_pools.build_arm(court(), tmp_path / "e6", tiny_tokenizer, [], draw=draw, run_tokens=8_000)
    assert asked == [asked[0], 2 * asked[0]] and len(shards) == 1
    assert record_of(tmp_path / "e6", court())["screening"]["wrong_script"] == 40


def test_too_little_in_the_declared_script_is_supply_limited(tmp_path, tiny_tokenizer):
    hindi = ["न्यायालय ने अपील खारिज कर दी " * 30 + str(i) for i in range(40)]
    out = tmp_path / "e6"
    assert build(court(), out, tiny_tokenizer,
                 {None: docs("supreme-court-judgments", "en", [*hindi, latin_and_devanagari(0, 20, 0)])},
                 run_tokens=8_000) == []
    record = record_of(out, court())
    assert (record["status"], record["screening"]["wrong_script"]) == ("supply_limited", 40)
    assert 0 < record["available_tokens"] < record["need_tokens"]


def test_the_court_arm_says_it_is_filtered():
    entry = arms_table()["E6-supreme-court-judgments"]
    assert arm_pools.SCRIPT_FILTER == {"supreme-court-judgments": 0.95}
    reason = " ".join(entry["reason"].split())
    assert "95% Latin letters" in reason and "R-M4-14" in reason
    assert "garbled" in reason and "R-M4-16" in reason


def test_declared_scripts_and_each_arms_share(tmp_path, tiny_tokenizer):
    table = arms_table()
    assert arm_pools.declared_scripts(table["E6-supreme-court-judgments"]) == {"Latin"}
    assert arm_pools.declared_scripts(table["E6-sansad-debates"]) == {"Latin", "Devanagari"}
    assert "Latin" in arm_pools.declared_scripts(table["E6-pmindia"])  # aligned pairs hold their English side
    assert "Latin" not in arm_pools.declared_scripts(table["E6-nemotron-indic-specialized"])
    shard = write_shard([("a", "abcdefgh"), ("b", "कखगघ")], tiny_tokenizer, tmp_path / "x", pack_id="x", lane="e6.x",
                        split="train", source_id="x", lang="en")
    found = arm_pools.pack_scripts(shard, tiny_tokenizer)
    assert arm_pools.declared_share([found["counts"]], {"Latin"}) == pytest.approx(8 / 12)
    assert arm_pools.declared_share([found["counts"], found["counts"]], {"Latin", "Devanagari"}) == 1.0


# ------------------------------------------------------------------------------------------ garbled judgments (R-M4-16)

ENGLISH = "the appeal of the state is dismissed and it was held that the order is to be set aside by the court"


def test_unknown_share_counts_private_use_and_unassigned_points_over_visible_characters():
    assert arm_pools.unknown_share("abcd") == 0.0
    assert arm_pools.unknown_share("abc\ue000") == pytest.approx(1 / 4)  # Private Use
    assert arm_pools.unknown_share("ab\U000e0000\U0010fffd") == pytest.approx(2 / 4)  # unassigned and Private Use
    assert arm_pools.unknown_share("a b\n\t c \x0e\u200d \ue001") == pytest.approx(1 / 4)  # spaces and controls unseen
    assert arm_pools.unknown_share("  \n") == 0.0


def test_stopword_share_is_of_the_words():
    assert arm_pools.stopword_share("The Court of the State") == pytest.approx(3 / 5)
    assert arm_pools.stopword_share("kzrq wvxb, plmq") == 0.0
    assert arm_pools.stopword_share("1 2 !!") == pytest.approx(0.0)
    assert arm_pools.stopword_share("") == 0.0


def test_garbled_judgments_are_dropped_and_counted(tmp_path, tiny_tokenizer):
    good = [f"{ENGLISH} in case {i}" for i in range(40)]
    broken_font = f"{ENGLISH} " + "\ue000\ue001\ue002 " * 20  # a PDF font without a text map
    mojibake = "Hkkjr ds mPpre U;k;ky; dk fu.kZ; vihy [kkfjt dh tkrh gS " * 8  # legacy Indic font, read as Latin
    hindi = "न्यायालय ने अपील खारिज कर दी " * 10
    a_little = f"{ENGLISH} " * 3 + "\ue000"  # under the 5%
    entry = court()
    out = tmp_path / "e6"
    items = docs("supreme-court-judgments", "en", [*good, broken_font, mojibake, hindi, a_little])
    (shard,) = arm_pools.build_arm(entry, out, tiny_tokenizer, [], draw=fake_draw({None: items}), run_tokens=8_000)
    built = decoded([shard], tiny_tokenizer)
    assert not any(t.startswith("Hkkjr") or t.count("\ue000") > 1 for t in built)
    screening = record_of(out, entry)["screening"]
    assert (screening["wrong_script"], screening["garbled"]) == (1, 2)  # each document counted once
    assert record_of(out, entry)["sampled_docs"] == len(items)


def test_other_arms_are_not_filtered_for_garbling(tmp_path, tiny_tokenizer):
    entry = arm("x", split="single", languages=["en"])
    out = tmp_path / "e6"
    broken = "kzrq " * 50 + "\ue000" * 50
    build(entry, out, tiny_tokenizer, {None: docs("x", "en", [broken])}, run_tokens=100)
    assert "garbled" not in record_of(out, entry)["screening"]


def test_scripts_report_unknown_code_points_and_documents_off_the_declared_script(tmp_path, tiny_tokenizer):
    shard = write_shard([("a", "abcdefgh"), ("b", "abc\ue000"), ("c", "कखगघ")], tiny_tokenizer, tmp_path / "x",
                        pack_id="x", lane="e6.x", split="train", source_id="x", lang="en")
    found = arm_pools.pack_scripts(shard, tiny_tokenizer, declared={"Latin"})
    assert (found["unknown"], found["visible"], found["docs_off_declared"]) == (1, 16, 1)


# ---------------------------------------------------------------------------- the dilution control (ruling R-M4-18)
CONTROL = "E6-control-fineweb2"


def control_arm(languages=("hi", "bn", "ta")) -> dict:
    return arm("fineweb-2", languages=languages) | {"id": CONTROL, "role": "control", "pack": "control-fineweb2",
                                                    "lane": "e6.control-fineweb2", "target_slice": None}


def test_the_control_arm_is_b0s_indic_source_in_its_own_packs():
    entry = arms_table()[CONTROL]
    b0 = yaml.safe_load((ROOT / "experiments" / "B0" / "pools.yaml").read_text(encoding="utf-8"))
    indic = b0["train"]["indic"]
    assert (entry["role"], entry["included"], entry["target_slice"]) == ("control", True, None)
    assert (entry["source"], entry["licence"], entry["fetch"]) == (indic["source"], indic["licence"], "sample")
    assert (entry["pack"], entry["lane"], entry["split"]) == ("control-fineweb2", "e6.control-fineweb2", "alpha0.3")
    assert set(entry["languages"]) == set(INDIC)
    assert arm_pools.pack_name(entry, "hi") == "control-fineweb2.hi"
    # the pinned revision and atlas status are B0's
    source = {s.id: s for s in load_registry(ROOT / "atlas" / "sources.yaml")}["fineweb-2"]
    frozen = json.loads((ROOT / "experiments" / "B0" / "results" / "pools.json").read_text(encoding="utf-8"))
    rows = [row for row in frozen["shards"] if row["split"] == "train" and row["lane"] == "indic"]
    assert {row["sources"][0]["revision"] for row in rows} == {source.sample["revision"]}
    assert {entry["status"]} == {row["status"] for row in rows}
    # not the stream E4's pool, and so B0, was read from
    assert entry["seed"] not in (arm_pools.SEED, b0["seed"])
    assert not arm_pools.screens_near_duplicates(entry)  # B0's indic lane is not screened for them
    assert list(arm_pools.load_arms(ARMS))[-1]["id"] == CONTROL


def test_the_control_excludes_b0s_and_e5s_documents_and_leaves_b0s_shards(tmp_path, tiny_tokenizer):
    entry = control_arm(languages=["hi"])
    out = tmp_path / "e6"
    frozen = out / "shards" / "train" / "fineweb-2.hi.bin"  # B0's copy, of the same source
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(b"b0")
    items = docs("fineweb-2", "hi", texts("hi", 200))
    by_id, by_hash, held_out = items[0], items[1], items[2]
    excluded = {"b0_train": ({by_id[0]}, {pools.text_hash(by_hash[1])}),
                "e5_held_out": (set(), {pools.text_hash(held_out[1])})}
    (shard,) = arm_pools.build_arm(entry, out, tiny_tokenizer, [], draw=fake_draw({"hi": items}), run_tokens=4_000,
                                   shares={"hi": 1.0}, excluded=excluded)
    assert shard.stem.name == "control-fineweb2.hi" and frozen.read_bytes() == b"b0"
    taken = set(decoded([shard], tiny_tokenizer))
    assert not taken & {by_id[1], by_hash[1], held_out[1]}
    record = record_of(out, entry)
    assert (record["screening"]["b0_train"], record["screening"]["e5_held_out"]) == (2, 1)
    assert (record["role"], record["source"], record["lane"]) == ("control", "fineweb-2", "e6.control-fineweb2")
    (row,) = record["rows"]
    assert (row["name"], row["sources"][0]["source"]) == ("control-fineweb2.hi", "fineweb-2")


def test_the_control_is_not_built_without_its_exclusions(tmp_path, tiny_tokenizer):
    entry = control_arm(languages=["hi"])
    with pytest.raises(ValueError, match="exclusions"):
        build(entry, tmp_path / "e6", tiny_tokenizer, {"hi": docs("fineweb-2", "hi", texts("hi", 200))},
              shares={"hi": 1.0})
    assert not list((tmp_path / "e6").rglob("*.bin"))


def test_control_exclusions_are_b0s_train_documents_and_e5s(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    slices = tmp_path / "e5"
    slices.mkdir()
    for name, text in (("indic_web.hi", "held out web"), ("stopwords.as", "held out stop words"),
                       ("pralekha.hi", "another source")):
        pq.write_table(pa.table({"doc_id": ["a"], "text": [text]}), slices / f"{name}.parquet")
    found = arm_pools.control_exclusions(base.root, base.pools, tiny_tokenizer, slices)
    ids, hashes = found["b0_train"]
    train = discover_shards(base.root / "shards", "train", base.tokenizer_sha256)
    assert hashes == pools.shard_hashes(train, tiny_tokenizer) and len(ids) >= 20 * len(train) / 2
    assert found["e5_held_out"] == (set(), {pools.text_hash("held out web"), pools.text_hash("held out stop words")})

    (base.root / "shards" / "train" / "code.bin").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        arm_pools.control_exclusions(base.root, base.pools, tiny_tokenizer, slices)


def test_control_exclusions_refuse_a_folder_without_e5s_documents(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    with pytest.raises(FileNotFoundError, match="E5"):
        arm_pools.control_exclusions(base.root, base.pools, tiny_tokenizer, tmp_path / "nothing")


def test_check_finds_a_control_document_that_b0_trains_on(tmp_path, tiny_tokenizer):
    base = make_b0(tmp_path, tiny_tokenizer, count=20)
    b0_train = discover_shards(base.root / "shards", "train", base.tokenizer_sha256)
    leaked = next(iter(pools.shard_texts(b0_train, tiny_tokenizer)))
    for name, items, status in (("clean", texts("fresh", 50), 0), ("leak", [leaked], 1)):
        out = tmp_path / name
        entry = control_arm(languages=["hi"])
        arm_pools.build_arm(entry, out, tiny_tokenizer, [], draw=fake_draw({"hi": docs("fineweb-2", "hi", items)}),
                            run_tokens=400 if name == "clean" else 4, shares={"hi": 1.0},
                            excluded={"b0_train": (set(), set())})
        path = tmp_path / f"{name}.json"
        arm_pools.e6_summary(base.pools, [record_of(out, entry)], path)
        arm_pools.copy_b0(base.root, base.pools, out)
        assert arm_pools.check(out, path, tiny_tokenizer, []) == status


def test_the_draw_takes_the_arms_own_seed(tmp_path, tiny_tokenizer, monkeypatch):
    seeds = []

    def drawer(entry, src, folder, *, seed):
        seeds.append(seed)
        return fake_draw({"hi": docs("fineweb-2", "hi", texts("hi", 200))})

    monkeypatch.setattr(arm_pools, "drawer", drawer)
    for entry in (control_arm(languages=["hi"]) | {"seed": 2345}, control_arm(languages=["hi"])):
        arm_pools.build_arm(entry, tmp_path / "e6", tiny_tokenizer, [], run_tokens=400, shares={"hi": 1.0},
                            registry=ROOT / "atlas" / "sources.yaml", excluded={"b0_train": (set(), set())})
    assert seeds == [2345, arm_pools.SEED]
