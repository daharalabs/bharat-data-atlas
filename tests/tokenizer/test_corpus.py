import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from bda.fetch.sample import SCHEMA
from bda.tokenizer import corpus
from bda.tokenizer.corpus import _draw_code as draw_code
from bda.tokenizer.corpus import _usable as usable
from bda.tokenizer.corpus import (
    build_corpus,
    code_request,
    flores_lines,
    gather_code,
    load_candidates,
    part_plan,
    pick_code,
    pick_json,
    read_corpus,
    save_candidates,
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
    """``parts``: {name: (texts, {size_words or share})}."""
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
    spec = make_spec(tmp_path, {"hi": (docs("hi", 100), {"size_words": 10}),
                                "en": (docs("en", 100), {"size_words": 10**9})})
    out = build_corpus(spec, tmp_path / "out", alpha=0, total_chars=800)
    parts = manifest_of(out)["parts"]
    assert parts["hi"]["chars"] == parts["en"]["chars"] == 400
    assert parts["hi"]["share"] == 0.5


def test_alpha_one_gives_proportional_shares(tmp_path):
    spec = make_spec(tmp_path, {"hi": (docs("hi", 200), {"size_words": 100}),
                                "en": (docs("en", 200), {"size_words": 300})})
    out = build_corpus(spec, tmp_path / "out", alpha=1, total_chars=1600)
    parts = manifest_of(out)["parts"]
    assert (parts["hi"]["chars"], parts["en"]["chars"]) == (400, 1200)


def test_fixed_share_is_taken_first():
    shares = temperature_shares({"a": 5, "b": 5}, 0.5, fixed={"json": 0.01})
    assert shares == pytest.approx({"a": 0.495, "b": 0.495, "json": 0.01})


def test_no_flores_sentence_in_corpus(tmp_path):
    planted = [f"first line\n  {FLORES_SENTENCE} \nlast line", FLORES_SENTENCE, "a clean document"]
    spec = make_spec(tmp_path, {"bn": (planted, {"size_words": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    written = (out / "bn.txt").read_text(encoding="utf-8")
    assert FLORES_SENTENCE not in written
    assert sorted(read_corpus(out)) == ["a clean document", "first line\nlast line"]
    record = manifest_of(out)["parts"]["bn"]
    assert record["flores_lines_dropped"] == 2
    assert record["docs_dropped_empty"] == 1


def test_one_document_per_line_and_read_back(tmp_path):
    spec = make_spec(tmp_path, {"code": (["def f():\r\n    return 1\rx", "y\n"], {"size_words": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    raw = (out / "code.txt").read_bytes().decode()
    assert raw.count("\n") == 2
    assert "\r" not in raw
    assert sorted(read_corpus(out)) == ["def f():\n    return 1\nx", "y\n"]


def test_alphas_are_slices_of_one_pool(tmp_path):
    spec = make_spec(tmp_path, {"hi": (docs("hi", 100), {"size_words": 10}),
                                "en": (docs("en", 100), {"size_words": 1000})})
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
    spec = make_spec(tmp_path, {"en": (docs("en", 100), {"size_words": 1})})
    first = (build_corpus(spec, tmp_path / "a", alpha=0.5, total_chars=400) / "en.txt").read_bytes()
    again = (build_corpus(spec, tmp_path / "b", alpha=0.5, total_chars=400) / "en.txt").read_bytes()
    other = (build_corpus(spec, tmp_path / "c", alpha=0.5, total_chars=400, seed=7) / "en.txt").read_bytes()
    assert first == again != other


def test_a_short_pool_is_recorded(tmp_path):
    spec = make_spec(tmp_path, {"as": (docs("as", 3), {"size_words": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=1000)
    record = manifest_of(out)["parts"]["as"]
    assert (record["target_chars"], record["chars"], record["pool_exhausted"]) == (1000, 24, True)


def test_pick_code_leaves_out_what_e3_measured():
    rows = [{"code": f"x = {i}\n"} for i in range(20)]
    texts = pick_code(rows, target=60, seed=1, exclude={"x = 3\n"})
    assert "x = 3\n" not in texts
    assert 50 < sum(map(len, texts)) <= 60
    assert texts == pick_code(rows, target=60, seed=1, exclude={"x = 3\n"})


def code_row(language, number):
    return {"language": language, "code": f"value_{number} = {number}\n", "license": "mit", "path": f"{number}.txt",
            "repo_name": "r"}


@pytest.mark.parametrize("workers", [1, 4])
def test_gather_code_reads_until_every_language_has_enough(workers):
    # Python is in every file, SQL only in every third one
    files = [f"file{i}" for i in range(30)]

    def read(file):
        i = int(file.removeprefix("file"))
        return [code_row("Python", i), *([code_row("SQL", 1000 + i)] if i % 3 == 0 else [])]

    excluded = {code_row("SQL", 1000)["code"]}
    pools, used, _ = gather_code(files, read, ["Python", "SQL"], {"mit"}, need=40, exclude=excluded,
                                       workers=workers)
    assert used == files[:10]  # SQL has 3 files of 18 characters or more only at file 9, without the excluded one
    assert all(sum(len(row["code"]) for row in pool) >= 40 for pool in pools.values())
    assert len(pools["Python"]) == 4  # no more is kept once a language has enough
    assert not excluded & {row["code"] for row in pools["SQL"]}


def test_gather_code_stops_when_the_files_run_out():
    pools, used, _ = gather_code(["a"], lambda file: [code_row("Go", 1)], ["Go"], {"mit"}, need=10**6, exclude=set())
    assert used == ["a"]
    assert len(pools["Go"]) == 1


def test_domain_shares_are_the_same_at_every_alpha(tmp_path):
    spec = make_spec(tmp_path, {"hi": (docs("hi", 200), {"size_words": 100}),
                                "as": (docs("as", 200), {"size_words": 300}),
                                "en": (docs("en", 200), {"share": 0.6})})
    for alpha, hindi in ((0, 0.2), (1, 0.1)):
        parts = manifest_of(build_corpus(spec, tmp_path / f"{alpha}", alpha=alpha, total_chars=800))["parts"]
        assert parts["en"]["target_share"] == 0.6
        assert parts["hi"]["target_share"] == pytest.approx(hindi)
        assert parts["hi"]["target_share"] + parts["as"]["target_share"] == pytest.approx(0.4)
        assert (parts["hi"]["size_words"], parts["hi"]["size_tag"]) == (100, "published")


def test_the_plan_of_the_e4_config():
    root = Path(__file__).parents[2]
    cfg = yaml.safe_load((root / "experiments/E4/corpus.yaml").read_text(encoding="utf-8"))
    languages = yaml.safe_load((root / cfg["e3"]["sources"]).read_text(encoding="utf-8"))["code"]["languages"]
    plan = part_plan(cfg, list(languages))
    words = {name: round(part["size_words"] / 1e6) for name, part in plan.items() if "size_words" in part}
    assert words == {"hi": 11174, "bn": 6154, "ta": 1937, "te": 891, "mr": 1541, "ur": 2733, "gu": 934,
                     "kn": 749, "ml": 1054, "pa": 523, "or": 334, "as": 98}
    shares = {name: part["share"] for name, part in plan.items() if "share" in part}
    assert cfg["shares"] == {"indic": 0.40, "en": 0.30, "code": 0.18, "math": 0.08, "json": 0.02}
    # the five weights add up to 0.98, so each share is its weight over 0.98
    assert shares == pytest.approx({"en": 0.30 / 0.98, "math": 0.08 / 0.98, "json": 0.02 / 0.98,
                                    **{f"code.{key}": 0.18 / 0.98 / 8 for key in languages}})
    assert 1 - sum(shares.values()) == pytest.approx(0.40 / 0.98)


def test_pick_json_leaves_out_what_e3_measured():
    rows = [{"tools": f'[{{"name":"t{i}"}}]', "answers": "[]"} for i in range(10)]
    used = {'[{"name":"t4"}]\n[]'}
    texts = pick_json(rows, ["tools", "answers"], seed=1, exclude=used, target=10_000)
    assert len(texts) == 9
    assert not used & set(texts)
    assert texts == pick_json(rows, ["tools", "answers"], seed=1, exclude=used, target=10_000)


def test_documents_e3_measured_are_left_out(tmp_path):
    spec = make_spec(tmp_path, {"math": (["kept", "measured by E3"], {"size_words": 1})})
    spec["parts"]["math"]["exclude"] = str(make_sample(tmp_path, "e3", ["measured by E3"]))
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    assert list(read_corpus(out)) == ["kept"]
    assert manifest_of(out)["parts"]["math"]["docs_excluded"] == 1


def test_code_candidates_are_reused_only_with_the_same_settings(tmp_path):
    path = tmp_path / "code_candidates.parquet"
    pools = {"Go": [{"code": "package a\n"}, {"code": "package b\n"}], "SQL": [{"code": "select 1;\n"}]}
    settings = {"revision": "a" * 40, "seed": 1, "filters": {"max_bytes": 5}}
    save_candidates(path, pools, {**settings, "need": 100, "files": ["f"]})
    loaded, record = load_candidates(path, settings, need=100)
    assert {name: [row["code"] for row in rows] for name, rows in loaded.items()} == {
        "Go": ["package a\n", "package b\n"], "SQL": ["select 1;\n"]}
    assert record["files"] == ["f"]
    assert load_candidates(path, settings, need=101) is None  # gathered for less than is wanted now
    assert load_candidates(path, {**settings, "seed": 2}, need=100) is None
    assert load_candidates(tmp_path / "none.parquet", settings, need=1) is None


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_a_line_separator_in_a_source_is_a_line_break(tmp_path, separator):
    texts = [f'x = "a{separator}b"\n', f"intro{separator}{FLORES_SENTENCE}{separator}outro"]
    spec = make_spec(tmp_path, {"code.go": (texts, {"size_words": 1})})
    out = build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10_000)
    assert sorted(read_corpus(out)) == ["intro\noutro", 'x = "a\nb"\n']
    assert FLORES_SENTENCE not in (out / "code.go.txt").read_text(encoding="utf-8")
    assert manifest_of(out)["parts"]["code.go"]["flores_lines_dropped"] == 1


E3_LANGUAGES = {"python": {"name": "Python"}, "go": {"name": "GO"}}
REPO_FILES = ["README.md", "data/test-0.parquet", *(f"data/train-{i}.parquet" for i in range(6))]


def write_e3(root, stem, texts, files=()):
    """An E3 sample under ``root/e3data`` and its committed manifest under ``root/e3results``."""
    for folder in ("e3data", "e3results/manifests"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    path = make_sample(root / "e3data", stem, texts)
    record = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "files": list(files)}
    (root / f"e3results/manifests/{stem}.manifest.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def code_setup(tmp_path, monkeypatch):
    """A config whose E3 source has six train files, of which E3 read two, one per language."""
    class Api:
        def list_repo_files(self, repo, **_):
            return REPO_FILES

    monkeypatch.setattr(corpus, "HfApi", Api)
    write_e3(tmp_path, "code.python", ["e3_python = 1\n"], files=["data/train-1.parquet"])
    write_e3(tmp_path, "code.go", ["package e3\n"], files=["data/train-4.parquet"])
    code = {"id": "code", "hf_id": "org/code", "revision": "a" * 40, "split": "train", "field": "code",
            "licences_kept": ["mit"], "languages": E3_LANGUAGES}
    (tmp_path / "e3.yaml").write_text(yaml.safe_dump({"code": code}), encoding="utf-8")
    return {"e3": {"sources": "e3.yaml", "data": "e3data", "results": "e3results"}, "code": {"seed": 1},
            "shares": {"indic": 0.5, "en": 0.1, "math": 0.1, "code": 0.2, "json": 0.1}, "streamed": {},
            "total_chars": 1000, "margin": 1.0}


def test_code_request_leaves_out_the_files_e3_read(tmp_path, code_setup):
    request = code_request(code_setup, tmp_path)
    assert sorted(request["files"]) == [f"data/train-{i}.parquet" for i in (0, 2, 3, 5)]
    assert request["e3_files_left_out"] == 2


def draw(tmp_path, cfg, **how):
    names = [f"code.{key}" for key in E3_LANGUAGES]
    parts = {name: {"sample": str(tmp_path / f"{name}.parquet")} for name in names}
    draw_code(cfg, tmp_path / "data", tmp_path, parts, dict.fromkeys(names, 1000), {name: {} for name in names}, **how)
    return {name: pq.read_table(parts[name]["sample"]).column("text").to_pylist() for name in names}


def test_drawn_code_leaves_out_the_documents_e3_measured(tmp_path, code_setup):
    pools = {"Python": [{"code": "e3_python = 1\n"}, {"code": "new = 2\n"}],
             "GO": [{"code": "package e3\n"}, {"code": "package new\n"}]}
    settings = code_request(code_setup, tmp_path)["settings"]
    save_candidates(tmp_path / "data/code_candidates.parquet", pools,
                    {**settings, "need": 10**6, "files": ["f"], "e3_files_left_out": 2, "dropped_while_reading": {}})
    assert draw(tmp_path, code_setup) == {"code.python": ["new = 2\n"], "code.go": ["package new\n"]}


def test_code_is_read_here_only_when_asked(tmp_path, code_setup, monkeypatch):
    calls = []

    def gather(request, exclude):
        calls.append(request["need"])
        return {"Python": [{"code": "new = 2\n"}], "GO": [{"code": "package new\n"}]}, {
            "files": ["f"], "e3_files_left_out": 2, "dropped_while_reading": {}}

    monkeypatch.setattr(corpus, "gather_request", gather)
    with pytest.raises(SystemExit, match="--read-code-here"):
        draw(tmp_path, code_setup)
    assert not calls
    assert draw(tmp_path, code_setup, read_here=True)["code.go"] == ["package new\n"]
    assert calls == [1000]


def test_an_e3_sample_that_does_not_match_its_manifest_is_refused(tmp_path, code_setup):
    make_sample(tmp_path / "e3data", "code.go", ["something else\n"])
    with pytest.raises(ValueError, match="sha256"):
        code_request(code_setup, tmp_path)


def test_a_new_e3_draw_invalidates_the_code_candidates(tmp_path, code_setup):
    path = tmp_path / "code_candidates.parquet"
    settings = code_request(code_setup, tmp_path)["settings"]
    save_candidates(path, {"GO": [{"code": "package a\n"}]}, {**settings, "need": 5})
    assert load_candidates(path, settings, need=5)
    write_e3(tmp_path, "code.go", ["package drawn again\n"], files=["data/train-4.parquet"])
    assert load_candidates(path, code_request(code_setup, tmp_path)["settings"], need=5) is None


def test_a_new_e3_draw_invalidates_the_pool(tmp_path):
    spec = make_spec(tmp_path, {"json": (["{}"], {"share": 0.5, "e3_sha256": "a"}), "hi": (["x"], {"size_words": 1})})
    part, pool = spec["parts"]["json"], tmp_path / "pool"
    sample_manifest = Path(part["sample"]).with_suffix(".manifest.json")
    record = {**json.loads(sample_manifest.read_text(encoding="utf-8")), "max_chars": 10, "e3_sha256": "a"}
    sample_manifest.write_text(json.dumps(record), encoding="utf-8")
    build_corpus(spec, tmp_path / "out", alpha=0.5, total_chars=10)
    Path(part["sample"]).unlink()  # only the pool is left, as after a run
    banned = flores_lines(spec["flores"])
    assert usable("json", part, pool, {"e3_sha256": "a"}, 10, 1234, banned)
    assert not usable("json", part, pool, {"e3_sha256": "b"}, 10, 1234, banned)  # the sample left out other documents
    assert not usable("json", {**part, "e3_sha256": "b"}, pool, {"e3_sha256": "a"}, 10, 1234, banned)
