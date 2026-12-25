import hashlib
import json
import shutil
from itertools import pairwise
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tokenizers import Tokenizer

from bda.atlas.registry import load_registry
from bda.proxy import pools
from bda.proxy.shards import discover_shards, open_shard

ROOT = Path(__file__).parents[2]
CONFIG = ROOT / "experiments" / "B0" / "pools.yaml"
LANGS = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te", "ur"]
NEWLINE = "\u2028"


def write_parquet(path: Path, texts: list[str], prefix: str = "d") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"doc_id": [f"{prefix}{i}" for i in range(len(texts))], "text": texts}), path)
    return path


def write_pool(folder: Path, name: str, texts: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pool = folder / f"{name}.txt"
    pool.write_text("".join(t.replace("\n", NEWLINE) + "\n" for t in texts), encoding="utf-8")
    meta = {"key": {"sample_sha256": "0" * 64}, "bytes": pool.stat().st_size}
    (folder / f"{name}.pool.json").write_text(json.dumps(meta), encoding="utf-8")


def numbered(word: str, count: int) -> list[str]:
    """Documents that share no word but their first, so that no two are near duplicates."""
    stem = word.replace(" ", "")
    return [f"{word} " + " ".join(f"{stem}{i}w{k}" for k in range(10)) for i in range(count)]


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def manifest(path: Path) -> Path:
    parts = {lang: {"domain": "indic", "share": 0.01 * (i + 1), "source": {"revision": "a" * 40}}
             for i, lang in enumerate(LANGS)}
    parts["en"] = {"domain": "en", "share": 0.5}
    path.write_text(json.dumps({"alpha": 0.3, "parts": parts}), encoding="utf-8")
    return path


def config(tmp: Path, *, docs_per_slice: int = 3, english: list[str] | None = None,
           spare: list[str] | None = None) -> dict:
    """A small pools config over files in ``tmp``: an english pack, a two-language code pack and one indic pack."""
    english = english or numbered("english", 60)
    write_pool(tmp / "pool", "en", english)
    write_pool(tmp / "pool", "code.a", numbered("alpha code", 60))
    write_pool(tmp / "pool", "code.b", numbered("beta code", 60))
    for lang in LANGS:
        write_pool(tmp / "pool", lang, numbered(f"indic {lang}", 40))
    write_parquet(tmp / "spare" / "en_global_spare.parquet", spare or numbered("spare", docs_per_slice), "s")
    (tmp / "spare_ids.json").write_text(
        json.dumps({"en_global": [f"s{i}" for i in range(docs_per_slice)]}), encoding="utf-8")
    write_parquet(tmp / "e3" / "math.parquet", numbered("math", 10))
    return {
        "seed": 7,
        "registry": str(ROOT / "atlas" / "sources.yaml"),
        "train": {
            "e4_pool": str(tmp / "pool"),
            "e4_manifest": str(manifest(tmp / "manifest.json")),
            "packs": [
                {"name": "fineweb-edu", "lane": "english", "source": "fineweb-edu", "licence": "ODC-By-1.0",
                 "tokens": 200, "pools": ["en"]},
                {"name": "code", "lane": "code", "source": "github-code-clean", "licence": "x", "tokens": 400,
                 "pools": ["code.a", "code.b"]},
            ],
            "indic": {"lane": "indic", "source": "fineweb-2", "licence": "ODC-By-1.0", "tokens": 1000},
        },
        "eval": {
            "docs_per_slice": docs_per_slice,
            "slices": [
                {"name": "en_global", "kind": "spare", "lane": "english", "lang": "en", "source": "fineweb",
                 "licence": "ODC-By-1.0", "spare_ids": str(tmp / "spare_ids.json"), "slices": str(tmp / "spare")},
                {"name": "math", "kind": "parquet", "lane": "math_stem", "lang": "en", "source": "finemath",
                 "licence": "ODC-By-1.0", "paths": [str(tmp / "e3" / "math.parquet")]},
            ],
        },
    }


def texts_of(info, tokenizer_path: Path) -> list[str]:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokens, offsets = open_shard(info)
    return [tokenizer.decode(tokens[a:b - 1].tolist(), skip_special_tokens=False)
            for a, b in pairwise(offsets)]


# ------------------------------------------------------------------------------------------------------ small functions


def test_text_hash_ignores_normalisation_and_whitespace():
    assert pools.text_hash("café  au\nlait") == pools.text_hash("café au lait")
    assert pools.text_hash("cafe") != pools.text_hash("café")


def test_indic_shares_sum_to_one_and_cover_12(tmp_path):
    shares = pools.indic_shares(manifest(tmp_path / "m.json"))
    assert sorted(shares) == LANGS and sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert shares["ur"] == pytest.approx(shares["as"] * 12)  # renormalised, proportions kept


def test_indic_shares_of_the_committed_e4_manifest():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    shares = pools.indic_shares(ROOT / cfg["train"]["e4_manifest"])
    assert sorted(shares) == LANGS and sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(shares, key=shares.get) == "hi"


def test_india_knowledge_first_paragraph_only():
    places = ["Tamil Nadu", "Delhi"]

    def article(text):
        return {"title": "t", "text": text}

    assert pools.india_knowledge(article("Chennai is the capital of Tamil Nadu.\n\nMore."), places)
    assert pools.india_knowledge(article("\n\nA city in India.\n\nMore."), places)
    assert not pools.india_knowledge(article("A city in France.\n\nIt trades with India."), places)
    assert not pools.india_knowledge(article("Indiana is a state.\n\nDelhi."), places)  # whole words only
    assert not pools.india_knowledge(article(""), places)


# ---------------------------------------------------------------------------------------------------------- train pools


def test_pool_stops_at_target_tokens(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    out = tmp_path / "out"
    shards = {info.pack_id: info for info in pools.build_train_pools(cfg, tiny_tokenizer, out)}

    assert sorted(shards) == sorted(["fineweb-edu", "code", *(f"fineweb-2.{lang}" for lang in LANGS)])
    english = shards["fineweb-edu"]
    _, offsets = open_shard(english)
    assert english.token_count >= 200 > int(offsets[-2])  # stops with the first document that reaches the target
    shares = pools.indic_shares(Path(cfg["train"]["e4_manifest"]))
    for lang in LANGS:
        assert shards[f"fineweb-2.{lang}"].token_count >= 1000 * shares[lang]
    by_language = {"alpha": 0, "beta": 0}
    _, offsets = open_shard(shards["code"])
    for i, text in enumerate(texts_of(shards["code"], tiny_tokenizer)):
        by_language[text.split()[0]] += int(offsets[i + 1] - offsets[i])
    assert all(count >= 200 for count in by_language.values()), by_language
    assert abs(by_language["alpha"] - by_language["beta"]) < 100
    assert (out / "shards" / "train" / "fineweb-edu.json").is_file()


def test_pool_that_runs_out_fails_loudly(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path, english=numbered("english", 1))
    with pytest.raises(ValueError, match="fineweb-edu.*ran out"):
        pools.build_train_pools(cfg, tiny_tokenizer, tmp_path / "out")
    assert not list((tmp_path / "out").rglob("fineweb-edu*"))


def test_shard_hashes_are_those_of_the_documents(tiny_tokenizer, tmp_path):
    docs = ["one\nline two <|endoftext|> still text", "নমস্তে   दुनिया 😀"]
    cfg = config(tmp_path, english=docs + numbered("english", 60))
    shards = pools.build_train_pools(cfg, tiny_tokenizer, tmp_path / "out")
    found = pools.shard_hashes(shards, tiny_tokenizer)
    assert {pools.text_hash(t) for t in docs} <= found


# ---------------------------------------------------------------------------------------------------------- eval slices


def test_eval_disjoint_from_train(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(pools, "_shuffled", lambda documents, *_: documents)  # the planted document comes first
    planted = "planted   document that the english pool also holds"
    english = [planted, *numbered("english", 60)]
    cfg = config(tmp_path, english=english)
    write_parquet(tmp_path / "e3" / "math.parquet", [planted.replace("   ", " "), *numbered("math", 5)])
    out = tmp_path / "out"
    train = pools.build_train_pools(cfg, tiny_tokenizer, out)
    hashes = pools.shard_hashes(train, tiny_tokenizer)
    assert pools.text_hash(planted) in hashes

    built = {info.slice: info for info in pools.build_eval_slices(cfg, tiny_tokenizer, hashes, out, train_shards=train)}

    assert sorted(built) == ["en_global", "math"] and all(info.split == "eval" for info in built.values())
    assert [info.doc_count for info in built.values()] == [3, 3]
    assert not (pools.shard_hashes(list(built.values()), tiny_tokenizer) & hashes)
    assert screening(out, "math")["dropped_in_train"] == 1


def test_eval_build_asserts_an_empty_intersection(tiny_tokenizer, tmp_path, monkeypatch):
    cfg = config(tmp_path)
    monkeypatch.setattr(pools, "shard_hashes", lambda *_: {"planted"})
    with pytest.raises(RuntimeError, match="share 1 documents"):
        pools.build_eval_slices(cfg, tiny_tokenizer, {"planted"}, tmp_path / "out", train_shards=[])


def test_slices_have_500_docs_or_fail_loudly(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path, docs_per_slice=500, spare=numbered("spare", 500))
    write_parquet(tmp_path / "e3" / "math.parquet", numbered("math", 499))
    with pytest.raises(ValueError, match="math.*499.*500"):
        pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])


def test_equal_slice_takes_the_same_from_each_file(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    cfg["eval"]["docs_per_slice"] = 7
    write_parquet(tmp_path / "spare" / "en_global_spare.parquet", numbered("spare", 7), "s")
    (tmp_path / "spare_ids.json").write_text(json.dumps({"en_global": [f"s{i}" for i in range(7)]}))
    paths = [write_parquet(tmp_path / "e3" / f"{n}.parquet", numbered(n, 20)) for n in ("alpha", "beta", "gamma")]
    cfg["eval"]["slices"][1]["paths"] = [str(p) for p in paths]
    built = pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])
    words = [text.split()[0] for text in texts_of(built[1], tiny_tokenizer)]
    assert {w: words.count(w) for w in set(words)} == {"alpha": 3, "beta": 2, "gamma": 2}


def test_spare_documents_must_be_the_listed_ones(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    (tmp_path / "spare_ids.json").write_text(json.dumps({"en_global": ["s0", "s1", "other"]}))
    with pytest.raises(ValueError, match="en_global.*spare_ids"):
        pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])


def test_fineweb2_slices_leave_out_e5_documents(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    repo = tmp_path / "repo"
    web = numbered("web", 12)
    write_parquet(repo / "data" / "hin_Deva" / "test" / "000.parquet", web)
    write_parquet(tmp_path / "e5" / "indic_web.hi.parquet", web[:4])
    write_parquet(tmp_path / "e5" / "stopwords.hi.parquet", web[4:8])
    cfg["eval"]["slices"] = [{
        "name": "indic", "kind": "fineweb2", "lane": "indic", "source": "fineweb-2", "licence": "ODC-By-1.0",
        "root": str(repo), "files": "data/{split}/test/*.parquet", "splits": {"hi": "hin_Deva"},
        "exclude": [str(tmp_path / "e5" / "indic_web.{lang}.parquet"),
                    str(tmp_path / "e5" / "stopwords.{lang}.parquet")],
    }]
    [built] = pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])
    assert built.slice == "indic.hi" and built.doc_count == 3
    assert set(texts_of(built, tiny_tokenizer)) <= set(web[8:])


def test_wikipedia_slice_keeps_india_articles(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    repo = tmp_path / "wiki"
    keep = [f"Town {i} is in India.\n\nIt is old." for i in range(3)]
    other = [f"Town {i} is in Spain.\n\nIt once traded with India." for i in range(5)]
    for n in range(2):
        path = repo / "20231101.en" / f"train-{n}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        texts = [*other, *keep[:2]] if n == 0 else keep[2:]
        pq.write_table(pa.table({"title": ["t"] * len(texts), "text": texts}), path)
    cfg["eval"]["slices"] = [{
        "name": "india_knowledge", "kind": "wikipedia", "lane": "english", "lang": "en", "source": "wikipedia",
        "licence": "CC-BY-SA-3.0", "root": str(repo), "files": "20231101.en/train-*.parquet", "scan_files": 2,
        "places": ["Delhi"],
    }]
    [built] = pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])
    assert sorted(texts_of(built, tiny_tokenizer)) == keep
    assert screening(tmp_path / "out", "india_knowledge")["taken_by_file"] == {"train-0.parquet": 2,
                                                                                 "train-1.parquet": 1}
    assert screening(tmp_path / "out", "india_knowledge")["village_first_paragraph"] == 0


def test_scanned_files_are_spread_evenly_over_the_file_numbers():
    names = [f"f{i:02d}" for i in range(41)]
    assert pools.spread(names, 6) == ["f03", "f10", "f17", "f23", "f30", "f37"]
    assert pools.spread(names[:2], 2) == names[:2]


def screening(out: Path, name: str) -> dict:
    manifest = json.loads((out / "shards" / "eval" / f"{name}.json").read_text(encoding="utf-8"))
    return manifest["sources"][0]["screening"]


def test_eval_drops_documents_half_contained_in_a_train_document(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(pools, "_shuffled", lambda documents, *_: documents)
    long = words("t", 200)
    cfg = config(tmp_path, english=[long, *numbered("english", 60)])
    mostly = words("t", 40) + " " + words("m", 20)  # 33 of its 53 8-word shingles are in the train document
    partly = words("t", 20) + " " + words("p", 60)  # 13 of 73
    write_parquet(tmp_path / "e3" / "math.parquet", [mostly, partly, *numbered("math", 5)])
    out = tmp_path / "out"
    train = pools.build_train_pools(cfg, tiny_tokenizer, out)
    hashes = pools.shard_hashes(train, tiny_tokenizer)

    built = pools.build_eval_slices(cfg, tiny_tokenizer, hashes, out, train_shards=train)

    math = texts_of(built[1], tiny_tokenizer)
    assert mostly not in math and partly in math and len(math) == 3  # refilled
    assert screening(out, "math")["dropped_near_train"] == 1
    assert screening(out, "math")["n"] == screening(out, "math")["wanted"] == 3


def test_containment_is_of_the_eval_document_in_one_train_document():
    doc = words("t", 100)
    halves = [words("t", 40) + " " + words("x", 50), " ".join(f"t{i}" for i in range(50, 100))]
    assert pools.contained_in({"d": doc}, halves) == set()  # each holds under half of it
    assert pools.contained_in({"d": doc}, [words("t", 70)]) == {"d"}


def test_eval_dedupes_within_and_across_slices_and_refills(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(pools, "_shuffled", lambda documents, *_: documents)
    one, spare = words("q", 60), numbered("spare", 3)
    cfg = config(tmp_path, spare=spare)
    write_parquet(tmp_path / "e3" / "math.parquet",
                  [one, one.replace("q59", "changed"), spare[0] + " tail", *numbered("math", 5)])
    out = tmp_path / "out"

    built = pools.build_eval_slices(cfg, tiny_tokenizer, set(), out, train_shards=[])

    math = texts_of(built[1], tiny_tokenizer)
    assert one in math and len(math) == 3 and not {t for t in math if t.startswith("spare")}
    counts = screening(out, "math")
    assert (counts["dropped_dup_in_slice"], counts["dropped_dup_cross_slice"], counts["n"]) == (1, 1, 3)
    assert screening(out, "en_global")["dropped_dup_in_slice"] == 0


def test_slice_that_runs_out_after_drops_keeps_the_smaller_n(tiny_tokenizer, tmp_path, capsys):
    one = words("q", 60)
    cfg = config(tmp_path)
    write_parquet(tmp_path / "e3" / "math.parquet", [one, one.replace("q59", "changed"), *numbered("math", 1)])
    out = tmp_path / "out"

    built = pools.build_eval_slices(cfg, tiny_tokenizer, set(), out, train_shards=[])

    assert built[1].doc_count == 2
    assert screening(out, "math")["n"] == 2 and screening(out, "math")["wanted"] == 3


def test_shards_record_research_only_and_atlas_status(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    cfg["eval"]["slices"][1] |= {"source": "xlam-60k", "research_only": True}
    built = pools.build_eval_slices(cfg, tiny_tokenizer, set(), tmp_path / "out", train_shards=[])
    records = {info.slice: json.loads((tmp_path / "out" / "shards" / "eval" / f"{info.slice}.json").read_text())
               ["sources"][0] for info in built}
    assert (records["math"]["research_only"], records["math"]["status"]) == (True, "amber")
    assert (records["en_global"]["research_only"], records["en_global"]["status"]) == (False, None)


def test_sample_is_drawn_again_when_data_files_change(tmp_path, monkeypatch):
    registry = yaml.safe_load((ROOT / "atlas" / "sources.yaml").read_text(encoding="utf-8"))
    [entry] = [e for e in registry if e["id"] == "pes2o"]
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    drawn = []

    def fake(source, folder, **settings):
        drawn.append(source.sample["data_files"])
        parquet = write_parquet(folder / "pes2o.parquet", ["a paper"])
        record = {"hf_id": source.hf_id, "revision": source.sample["revision"], "files": [source.sample["data_files"]],
                  "rows": 1, "chars": 7, "sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(), **settings}
        parquet.with_suffix(".manifest.json").write_text(json.dumps(record))
        return parquet

    monkeypatch.setattr(pools, "sample_source", fake)
    cfg, pack = {"registry": str(path)}, {"source": "pes2o", "sample": {"max_chars": 10, "seed": 1}}
    pools._sample(cfg, pack, tmp_path / "samples")
    pools._sample(cfg, pack, tmp_path / "samples")
    assert len(drawn) == 1  # kept
    entry["sample"]["data_files"] = "data/v3/train-*.json.gz"
    path.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    pools._sample(cfg, pack, tmp_path / "samples")
    assert drawn == ["data/v2/train-*.json.gz", "data/v3/train-*.json.gz"]


# ------------------------------------------------------------------------------------------------------------------ CLI


def test_cli_builds_summary_with_tokenizer_override(tiny_tokenizer, tmp_path, capsys):
    cfg = config(tmp_path)
    path = tmp_path / "pools.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out, summary = tmp_path / "out", tmp_path / "results" / "pools.json"

    args = ["--config", str(path), "--out", str(out), "--summary", str(summary), "--tokenizer", str(tiny_tokenizer)]
    assert pools.main(args) == 0

    assert "train ∩ eval documents: 0" in capsys.readouterr().out
    text = summary.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["setup"]["tag"] == "measured" and record["train_eval_intersection"] == 0
    assert 0 < record["train_distinct_documents"] <= sum(s["docs"] for s in record["shards"] if s["split"] == "train")
    assert len(record["shards"]) == 14 + 2
    assert all(not Path(s["path"]).is_absolute() and s["licence"] for s in record["shards"])
    assert str(tmp_path) not in text and "lazy dog" not in text  # no local paths, no document text
    for shard in record["shards"]:
        assert shard["research_only"] is False and "status" in shard
        assert (shard["split"] == "eval") == ("screening" in shard)
        assert shard["bytes"] == 2 * shard["tokens"] and shard["tokens"] >= shard.get("need_tokens", 0)
    train = discover_shards(out / "shards", "train", record["setup"]["tokenizer_sha256"])
    assert len(train) == 14


def test_cli_refuses_a_shard_left_over_from_another_config(tiny_tokenizer, tmp_path):
    cfg = config(tmp_path)
    path = tmp_path / "pools.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "out"
    args = ["--config", str(path), "--out", str(out), "--summary", str(tmp_path / "s.json"),
            "--tokenizer", str(tiny_tokenizer)]
    pools.main(args)
    for file in (out / "shards" / "train").glob("code.*"):
        shutil.copy(file, file.with_name("old" + file.name))
    with pytest.raises(RuntimeError, match="expected"):
        pools.main(args)


# -------------------------------------------------------------------------------------------------------- the config


def test_config_lists_16_train_packs_and_18_eval_slices():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    shares = pools.indic_shares(ROOT / cfg["train"]["e4_manifest"])
    train, evals = pools.expected_names(cfg, shares)
    assert len(train) == 16 and len(evals) == 18
    assert {"fineweb-edu", "code", "finemath", "pes2o", "fineweb-2.as"} <= set(train)
    assert {"en_global", "en_indian", "india_knowledge", "code", "math", "agentic_json", "indic.as"} <= set(evals)
    assert cfg["eval"]["docs_per_slice"] == 500
    packs = {p["name"]: p["tokens"] for p in cfg["train"]["packs"]}
    assert packs == {"fineweb-edu": 60_500_000, "code": 16_500_000, "finemath": 8_250_000, "pes2o": 8_250_000}
    assert cfg["train"]["indic"]["tokens"] == 16_500_000
    [wiki] = [s for s in cfg["eval"]["slices"] if s["kind"] == "wikipedia"]
    assert len(set(wiki["places"])) == 36 and wiki["scan_files"] == 6
    assert [s["name"] for s in cfg["eval"]["slices"] if s.get("research_only")] == ["agentic_json"]


def test_config_licences_and_revisions_match_the_registry():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    registry = {s.id: s for s in load_registry(ROOT / "atlas" / "sources.yaml")}
    entries = [*cfg["train"]["packs"], cfg["train"]["indic"], *cfg["eval"]["slices"]]
    for entry in entries:
        assert entry["licence"]
        if entry["source"] in registry:
            assert entry["licence"] == registry[entry["source"]].licence, entry["source"]
    pes2o = registry["pes2o"].sample
    assert pes2o["config"] is None and pes2o["data_files"] == "data/v2/train-*.json.gz"
    assert pes2o["revision"] == "636a503e44a3ca1b58e01fb61eab0825cd574de0"


def test_containing_names_the_document_that_holds_a_key():
    held, other = words("t", 100), words("u", 100)
    train = [("a", words("z", 30)), ("b", " ".join(held.split()[:65]) + " " + words("n", 9)),
             ("c", held + " " + other), ("d", " ".join(held.split()[:30]))]
    found = list(pools.containing({"one": held, "two": other}, train))
    assert found == [("b", {"one"}), ("c", {"one", "two"})]
    assert pools.contained_in({"one": held, "two": other}, [text for _, text in train]) == {"one", "two"}
