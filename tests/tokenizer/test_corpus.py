import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bda.fetch.sample import SCHEMA
from bda.tokenizer.corpus import (
    balanced_quotas,
    build_corpus,
    pick_code,
    pick_json,
    read_corpus,
    temperature_shares,
)
from bda.tokenizer.flores import LANGS, SPLITS

FLORES_SENTENCE = "ক্ষুদ্র এই বাক্যটি শুধু পরীক্ষার জন্য লেখা।"  # stands in for a FLORES sentence


def make_flores(root):
    for split in SPLITS:
        folder = root / "flores200_dataset" / split
        folder.mkdir(parents=True)
        for code in LANGS:
            line = FLORES_SENTENCE if (code, split) == ("ben_Beng", "devtest") else f"held out {code} {split}"
            (folder / f"{code}.{split}").write_text(line + "\n", encoding="utf-8")
    return root


def make_sample(folder, name, texts, **extra):
    path = folder / f"{name}.parquet"
    columns = {"doc_id": [str(i) for i in range(len(texts))], "text": texts,
               "source_id": [name] * len(texts), "lang": [name] * len(texts)}
    pq.write_table(pa.table(columns, schema=SCHEMA), path)
    record = {"source_id": name, "hf_id": f"org/{name}", "revision": "a" * 40, "seed": 1234,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **extra}
    path.with_suffix(".manifest.json").write_text(json.dumps(record), encoding="utf-8")
    return path


def make_spec(tmp_path, parts):
    """``parts``: {name: (texts, {available_chars or share})}."""
    samples = tmp_path / "samples"
    samples.mkdir(exist_ok=True)
    return {"flores": str(make_flores(tmp_path / "flores")), "pool": str(tmp_path / "pool"),
            "parts": {name: {"sample": str(make_sample(samples, name, texts)), **how}
                      for name, (texts, how) in parts.items()}}


def manifest_of(out):
    return json.loads((out / "corpus_manifest.json").read_text(encoding="utf-8"))


def docs(tag, count):
    return [f"{tag} {i:05d}" for i in range(count)]  # every document has len(tag) + 6 characters


def test_alpha_zero_gives_uniform_shares(tmp_path):
    assert temperature_shares({"a": 10, "b": 1000, "c": 10**9}, 0) == pytest.approx({"a": 1 / 3, "b": 1 / 3,
                                                                                   "c": 1 / 3})
    spec = make_spec(tmp_path, {"hi": (docs("hi", 100), {"available_chars": 10}),
                                "en": (docs("en", 100), {"available_chars": 10**9})})
    out = build_corpus(spec, tmp_path / "out", alpha=0, total_chars=800)
    parts = manifest_of(out)["parts"]
    assert parts["hi"]["chars"] == parts["en"]["chars"] == 400
    assert parts["hi"]["share"] == 0.5


def test_alpha_one_gives_proportional_shares(tmp_path):
    spec = make_spec(tmp_path, {"hi": (docs("hi", 200), {"available_chars": 100}),
                                "en": (docs("en", 200), {"available_chars": 300})})
    out = build_corpus(spec, tmp_path / "out", alpha=1, total_chars=1600)
    parts = manifest_of(out)["parts"]
    assert (parts["hi"]["chars"], parts["en"]["chars"]) == (400, 1200)


def test_fixed_share_is_taken_first():
    shares = temperature_shares({"a": 5, "b": 5}, 0.5, fixed={"json": 0.01})
    assert shares == pytest.approx({"a": 0.495, "b": 0.495, "json": 0.01})


def test_no_flores_sentence_in_corpus(tmp_path):
    planted = [f"first line\n  {FLORES_SENTENCE} \nlast line", FLORES_SENTENCE, "a clean document"]
    spec = make_spec(tmp_path, {"bn": (planted, {"available_chars": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    written = (out / "bn.txt").read_text(encoding="utf-8")
    assert FLORES_SENTENCE not in written
    assert sorted(read_corpus(out)) == ["a clean document", "first line\nlast line"]
    record = manifest_of(out)["parts"]["bn"]
    assert record["flores_lines_dropped"] == 2
    assert record["docs_dropped_empty"] == 1


def test_one_document_per_line_and_read_back(tmp_path):
    spec = make_spec(tmp_path, {"code": (["def f():\r\n    return 1\rx", "y\n"], {"available_chars": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    raw = (out / "code.txt").read_bytes().decode()
    assert raw.count("\n") == 2
    assert "\r" not in raw
    assert sorted(read_corpus(out)) == ["def f():\n    return 1\nx", "y\n"]


def test_alphas_are_slices_of_one_pool(tmp_path):
    spec = make_spec(tmp_path, {"hi": (docs("hi", 100), {"available_chars": 10}),
                                "en": (docs("en", 100), {"available_chars": 1000})})
    low = build_corpus(spec, tmp_path / "low", alpha=0, total_chars=800)
    high = build_corpus(spec, tmp_path / "high", alpha=1, total_chars=800)
    pool = (tmp_path / "pool" / "en.txt").read_bytes()
    for out in (low, high):
        data = (out / "en.txt").read_bytes()
        assert pool.startswith(data)
        assert manifest_of(out)["parts"]["en"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert len((high / "en.txt").read_bytes()) > len((low / "en.txt").read_bytes())
    assert str(tmp_path) not in (low / "corpus_manifest.json").read_text(encoding="utf-8")


def test_the_same_seed_gives_the_same_corpus_and_another_does_not(tmp_path):
    spec = make_spec(tmp_path, {"en": (docs("en", 100), {"available_chars": 1})})
    first = (build_corpus(spec, tmp_path / "a", alpha=0.5, total_chars=400) / "en.txt").read_bytes()
    again = (build_corpus(spec, tmp_path / "b", alpha=0.5, total_chars=400) / "en.txt").read_bytes()
    other = (build_corpus(spec, tmp_path / "c", alpha=0.5, total_chars=400, seed=7) / "en.txt").read_bytes()
    assert first == again != other


def test_a_short_pool_is_recorded(tmp_path):
    spec = make_spec(tmp_path, {"as": (docs("as", 3), {"available_chars": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=1000)
    record = manifest_of(out)["parts"]["as"]
    assert (record["target_chars"], record["chars"], record["pool_exhausted"]) == (1000, 24, True)


def test_balanced_quotas_give_short_languages_all_they_have():
    assert balanced_quotas({"sql": 10, "java": 1000, "go": 1000}, 310) == {"sql": 10, "go": 150, "java": 150}
    assert balanced_quotas({"sql": 10, "go": 20}, 100) == {"sql": 10, "go": 20}


def test_pick_code_leaves_out_what_e3_measured():
    pools = {"Python": [{"code": f"x = {i}\n"} for i in range(20)], "Go": [{"code": "package main\n"}]}
    texts, chars = pick_code(pools, target=60, seed=1, exclude={"x = 3\n"})
    assert "x = 3\n" not in texts
    assert "package main\n" in texts
    assert chars["Go"] == 13
    assert sum(map(len, texts)) == sum(chars.values()) <= 60


def test_pick_json_leaves_out_what_e3_measured():
    rows = [{"tools": f'[{{"name":"t{i}"}}]', "answers": "[]"} for i in range(10)]
    used = {'[{"name":"t4"}]\n[]'}
    texts = pick_json(rows, ["tools", "answers"], seed=1, exclude=used, target=10_000)
    assert len(texts) == 9
    assert not used & set(texts)
    assert texts == pick_json(rows, ["tools", "answers"], seed=1, exclude=used, target=10_000)


def test_documents_e3_measured_are_left_out(tmp_path):
    spec = make_spec(tmp_path, {"math": (["kept", "measured by E3"], {"available_chars": 1})})
    spec["parts"]["math"]["exclude"] = str(make_sample(tmp_path, "e3", ["measured by E3"]))
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    assert list(read_corpus(out)) == ["kept"]
    assert manifest_of(out)["parts"]["math"]["docs_excluded"] == 1
