import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard

from bda.atlas.registry import Source
from bda.fetch import sample as sampler
from bda.fetch.sample import read_sample, sample_source

COLUMNS = ["doc_id", "text", "source_id", "lang"]
MANIFEST_KEYS = {"source_id", "hf_id", "revision", "files", "config", "split", "lang", "max_chars", "max_docs"}
MANIFEST_KEYS |= {"rows", "chars", "sha256", "seed", "created_utc", "shuffle_buffer", "reader", "capped"}
REV = "0123456789abcdef0123456789abcdef01234567"
TEXTS = [f"document number {i:03d}" for i in range(200)]


@pytest.fixture(autouse=True)
def no_download_count(request, monkeypatch):
    """Offline tests: no download-count ping to the Hub."""
    if not request.node.get_closest_marker("net"):
        monkeypatch.setattr(datasets.config, "HF_UPDATE_DOWNLOAD_COUNTS", False)


def make(sample: dict, **changes) -> Source:
    base = Source(
        id="alpha",
        name="Alpha Corpus",
        url="https://example.org/alpha",
        hf_id="org/alpha",
        licence="CC-BY-4.0",
        gated="no",
        origin="human",
        stages=("PT",),
        status="green",
        reason="Open Hindi web text.",
        course_ref=None,
        languages=("hi", "bn"),
        sample=sample,
    )
    return replace(base, **changes)


def local(tmp_path, texts=TEXTS, **columns) -> Source:
    """A source whose ``data_files`` is a parquet file written here."""
    path = tmp_path / "fixture.parquet"
    pq.write_table(pa.table({"text": texts, **columns}), path)
    sample = {"config": None, "split": "train", "text_field": "text", "data_files": str(path)}
    if "language" in columns:
        sample["lang_field"] = "language"
    return make(sample)


def manifest_of(parquet) -> dict:
    return json.loads(parquet.with_name(parquet.name.removesuffix(".parquet") + ".manifest.json").read_text())


@pytest.fixture
def no_hub(monkeypatch):
    """Fail if a test that should stay local asks the Hub for a revision."""

    def refuse():
        raise AssertionError("asked the Hub")

    monkeypatch.setattr(sampler, "HfApi", refuse)


@pytest.fixture
def fake_hub(monkeypatch):
    """Stand in for the Hub: one revision, and a stream of two rows per config. Return the recorded calls."""
    calls = []

    class Api:
        def dataset_info(self, hf_id):
            return SimpleNamespace(sha=REV)

    def builder(hf_id, config, *, revision):
        calls.append((hf_id, config, revision))
        root = f"hf://datasets/{hf_id}@{revision}/data/{config}"
        files = {split: [f"{root}/{split}/000.parquet"] for split in ("train", "hin", "ben")}

        def stream(split):
            rows = [{"text": f"{config} {split} one"}, {"text": f"{config} {split} two"}]
            return datasets.IterableDataset.from_generator(lambda: iter(rows))

        # not a parquet config: streamed by datasets
        return SimpleNamespace(config=SimpleNamespace(data_files=files), as_streaming_dataset=stream)

    monkeypatch.setattr(sampler, "HfApi", Api)
    monkeypatch.setattr(sampler, "load_dataset_builder", builder)
    return calls


def test_sample_local_parquet_deterministic(tmp_path, no_hub):
    src = local(tmp_path)
    first = sample_source(src, tmp_path / "a")
    second = sample_source(src, tmp_path / "b")
    assert first == tmp_path / "a" / "alpha.parquet"
    digest = hashlib.sha256(first.read_bytes()).hexdigest()
    assert manifest_of(first)["sha256"] == digest == manifest_of(second)["sha256"]
    texts = read_sample(first)["text"].to_pylist()
    assert sorted(texts) == TEXTS
    assert texts != TEXTS  # shuffled
    other = sample_source(src, tmp_path / "c", seed=7)
    assert read_sample(other)["text"].to_pylist() != texts


def test_columns_and_manifest(tmp_path, no_hub):
    path = sample_source(local(tmp_path), tmp_path / "out")
    table = read_sample(path)
    assert table.column_names == COLUMNS
    assert table["source_id"].unique().to_pylist() == ["alpha"]
    assert table["lang"].null_count == table.num_rows == 200
    manifest = manifest_of(path)
    assert set(manifest) == MANIFEST_KEYS
    assert (manifest["source_id"], manifest["hf_id"], manifest["seed"]) == ("alpha", "org/alpha", 1234)
    assert manifest["revision"] is None  # a local file has no commit
    assert manifest["files"] == ["fixture.parquet"]  # no absolute paths: manifests are committed
    assert manifest["rows"] == 200
    assert manifest["chars"] == sum(map(len, TEXTS))
    assert (manifest["config"], manifest["split"], manifest["lang"]) == (None, "train", None)
    assert (manifest["max_chars"], manifest["max_docs"]) == (200_000_000, None)
    assert datetime.fromisoformat(manifest["created_utc"]).utcoffset().total_seconds() == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["alpha.manifest.json", "alpha.parquet"]


def test_sample_respects_max_chars(tmp_path, no_hub):
    size = len(TEXTS[0])
    path = sample_source(local(tmp_path), tmp_path / "out", max_chars=10 * size + 5)
    assert read_sample(path).num_rows == 10
    assert manifest_of(path)["chars"] == 10 * size


def test_sample_respects_max_docs(tmp_path, no_hub):
    path = sample_source(local(tmp_path), tmp_path / "out", max_docs=7)
    assert read_sample(path).num_rows == 7


def test_more_rows_than_one_write_batch(tmp_path, no_hub):
    texts = [f"row {i}" for i in range(2500)]
    path = sample_source(local(tmp_path, texts), tmp_path / "out")
    assert sorted(read_sample(path)["text"].to_pylist()) == sorted(texts)


def test_every_data_file_is_read(tmp_path, no_hub):
    for name in ("a", "b"):
        pq.write_table(pa.table({"text": [f"{name}{i}" for i in range(3)]}), tmp_path / f"{name}.parquet")
    src = make({"config": None, "split": "train", "text_field": "text", "data_files": str(tmp_path / "*.parquet")})
    table = read_sample(sample_source(src, tmp_path / "out"))
    assert sorted(table["text"].to_pylist()) == ["a0", "a1", "a2", "b0", "b1", "b2"]


def test_first_rows_do_not_need_the_whole_row_group(tmp_path, monkeypatch):
    # sangraha keeps about 150,000 rows in one row group: 390 MB of text, fetched whole before the first row
    path = tmp_path / "one-group.parquet"
    texts = [hashlib.sha256(str(i).encode()).hexdigest() * 2 for i in range(50_000)]
    pq.write_table(pa.table({"text": texts}), path, row_group_size=len(texts))
    read = []

    class Counting(io.FileIO):
        def read(self, size=-1):
            data = super().read(size)
            read.append(len(data))
            return data

    monkeypatch.setattr(sampler.fsspec, "open", lambda name, mode: Counting(name))
    assert next(sampler._parquet_rows([str(path)], ("text",))) == {"text": texts[0]}
    assert sum(read) < path.stat().st_size / 2


def test_doc_id_stable(tmp_path, no_hub):
    table = read_sample(sample_source(local(tmp_path), tmp_path / "out", max_docs=5))
    for doc_id, text in zip(table["doc_id"].to_pylist(), table["text"].to_pylist()):
        assert doc_id == hashlib.sha256(("alpha\x00" + text).encode()).hexdigest()[:16]


def test_text_is_nfc_and_empty_texts_are_dropped(tmp_path, no_hub):
    decomposed = unicodedata.normalize("NFD", "caf\u00e9 \u09cb")
    composed = unicodedata.normalize("NFC", decomposed)
    assert composed != decomposed
    path = sample_source(local(tmp_path, [decomposed, "", "  \n\t", None]), tmp_path / "out")
    table = read_sample(path)
    assert table["text"].to_pylist() == [composed]
    assert table["doc_id"].to_pylist() == [hashlib.sha256(("alpha\x00" + composed).encode()).hexdigest()[:16]]


def test_lang_field_filters_rows(tmp_path, no_hub):
    src = local(tmp_path, ["a", "b", "c", "d"], language=["hi", "bn", "hi", "bn"])
    path = sample_source(src, tmp_path / "out", lang="bn")
    assert path.name == "alpha.bn.parquet"
    table = read_sample(path)
    assert sorted(table["text"].to_pylist()) == ["b", "d"]
    assert table["lang"].to_pylist() == ["bn", "bn"]
    manifest = manifest_of(path)
    assert (manifest["rows"], manifest["lang"], manifest["split"]) == (2, "bn", "train")


def test_no_matching_rows_is_an_error(tmp_path, no_hub):
    src = local(tmp_path, ["a"], language=["hi"])
    with pytest.raises(RuntimeError, match=r"org/alpha.*no documents sampled"):  # the audit looks for the phrase
        sample_source(src, tmp_path / "out", lang="ta")
    assert list((tmp_path / "out").iterdir()) == []


def test_lang_configs_pick_the_config(tmp_path, fake_hub):
    src = make({"config": "hin_Deva", "split": "train", "text_field": "text", "lang_configs": {"bn": "ben_Beng"}})
    path = sample_source(src, tmp_path, lang="bn")
    assert fake_hub == [("org/alpha", "ben_Beng", REV)]
    assert sorted(read_sample(path)["text"].to_pylist()) == ["ben_Beng train one", "ben_Beng train two"]
    manifest = manifest_of(path)
    assert manifest["revision"] == REV
    assert (manifest["config"], manifest["split"], manifest["lang"]) == ("ben_Beng", "train", "bn")
    assert manifest["files"] == ["data/ben_Beng/train/000.parquet"]


def test_without_lang_the_config_is_used_as_is(tmp_path, fake_hub):
    src = make({"config": "hin_Deva", "split": "train", "text_field": "text", "lang_configs": {"bn": "ben_Beng"}})
    sample_source(src, tmp_path)
    assert fake_hub == [("org/alpha", "hin_Deva", REV)]


def test_lang_missing_from_lang_configs(tmp_path, fake_hub):
    src = make({"config": "hin_Deva", "split": "train", "text_field": "text", "lang_configs": {"bn": "ben_Beng"}})
    with pytest.raises(ValueError, match=r"alpha.*'ta'"):
        sample_source(src, tmp_path / "out", lang="ta")
    assert fake_hub == []
    assert not (tmp_path / "out").exists()


def test_lang_splits_pick_the_split(tmp_path, fake_hub):
    src = make({"config": "verified", "split": "hin", "text_field": "text", "lang_splits": {"bn": "ben"}})
    path = sample_source(src, tmp_path, lang="bn", max_chars=1000, max_docs=2)
    assert sorted(read_sample(path)["text"].to_pylist()) == ["verified ben one", "verified ben two"]
    manifest = manifest_of(path)
    assert manifest["files"] == ["data/verified/ben/000.parquet"]
    assert (manifest["config"], manifest["split"], manifest["lang"]) == ("verified", "ben", "bn")
    assert (manifest["max_chars"], manifest["max_docs"]) == (1000, 2)


def test_lang_missing_from_lang_splits(tmp_path, fake_hub):
    src = make({"config": "verified", "split": "hin", "text_field": "text", "lang_splits": {"bn": "ben"}})
    with pytest.raises(ValueError, match=r"alpha.*'ta'"):
        sample_source(src, tmp_path / "out", lang="ta")
    assert fake_hub == []


def test_lang_without_mapping_raises(tmp_path, fake_hub):
    src = make({"config": "indic", "split": "hin", "text_field": "text"})
    with pytest.raises(ValueError, match=r"alpha.*'bn'"):
        sample_source(src, tmp_path / "out", lang="bn")
    assert fake_hub == []
    assert not (tmp_path / "out").exists()


def test_repo_data_files_are_pinned_to_the_revision(tmp_path, fake_hub, monkeypatch):
    calls = []
    stream = datasets.IterableDataset.from_generator(lambda: iter([{"text": "x"}]))

    def builder(path, *, data_files):
        calls.append((path, data_files))
        return SimpleNamespace(config=None, as_streaming_dataset=lambda split: stream)

    monkeypatch.setattr(sampler, "load_dataset_builder", builder)
    src = make({"config": None, "split": "dev", "text_field": "text", "data_files": ["data/dev/*.parquet"]})
    manifest = manifest_of(sample_source(src, tmp_path))
    assert calls == [("parquet", {"dev": [f"hf://datasets/org/alpha@{REV}/data/dev/*.parquet"]})]
    assert manifest["revision"] == REV
    assert manifest["files"] == ["data/dev/*.parquet"]


@pytest.mark.parametrize("changes", [{"sample": None}, {"hf_id": None}])
def test_source_that_cannot_be_sampled(tmp_path, changes):
    src = make({"config": None, "split": "train", "text_field": "text"})
    with pytest.raises(ValueError, match="alpha"):
        sample_source(replace(src, **changes), tmp_path)


def failing_stream(monkeypatch):
    def rows():
        yield from ({"text": f"row {i}"} for i in range(1500))
        raise ConnectionError("network dropped")

    stream = datasets.IterableDataset.from_generator(rows)
    monkeypatch.setattr(sampler, "_open_stream", lambda src, config, split, columns: (stream, REV, [], "datasets"))
    monkeypatch.setattr(sampler, "SHUFFLE_BUFFER", 10)  # so that rows reach the file before the failure


def test_sampler_atomic_write(tmp_path, monkeypatch):
    failing_stream(monkeypatch)
    src = make({"config": None, "split": "train", "text_field": "text"})
    with pytest.raises(RuntimeError, match=r"org/alpha.*network dropped"):
        sample_source(src, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_failed_rerun_keeps_the_previous_sample(tmp_path, monkeypatch):
    src = local(tmp_path)
    path = sample_source(src, tmp_path / "out")
    before = {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()}
    failing_stream(monkeypatch)
    with pytest.raises(RuntimeError):
        sample_source(src, tmp_path / "out")
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()} == before
    assert path.exists()


def test_parquet_never_exists_without_its_manifest(tmp_path, monkeypatch, no_hub):
    src = local(tmp_path)
    path = sample_source(src, tmp_path / "out", max_docs=3)  # an older sample is there
    real = os.replace

    def replace_manifest_only(source, target):
        if str(target).endswith(".parquet"):
            raise OSError("killed between the two renames")
        real(source, target)

    monkeypatch.setattr(sampler.os, "replace", replace_manifest_only)
    with pytest.raises(OSError, match="between"):
        sample_source(src, tmp_path / "out")
    assert not path.exists()  # the old parquet must not sit next to the new manifest
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["alpha.manifest.json"]


# Its own process, because reading a Hub parquet file and stopping early once hung the interpreter at exit.
SMOKE = """
import sys
from pathlib import Path
from bda.atlas.registry import load_registry
from bda.fetch import sample

sample.SHUFFLE_BUFFER = 50  # fetch 50 documents, not the 10,000 of a full buffer
(src,) = [s for s in load_registry(Path(sys.argv[1])) if s.id == "fineweb-2"]
sample.sample_source(src, Path(sys.argv[2]), lang="bn", max_docs=50)
"""


@pytest.mark.net
def test_sample_hf_smoke(tmp_path):
    registry = Path(__file__).parents[2] / "atlas" / "sources.yaml"
    subprocess.run([sys.executable, "-c", SMOKE, str(registry), str(tmp_path)], check=True, timeout=300)
    path = tmp_path / "fineweb-2.bn.parquet"
    manifest = manifest_of(path)
    assert read_sample(path).num_rows == manifest["rows"] == 50
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["revision"])
    assert manifest["files"] and all(f.startswith("data/ben_Beng/train/") for f in manifest["files"])
    assert re.search("[\u0980-\u09ff]", read_sample(path)["text"][0].as_py())  # Bengali script


def test_data_files_may_be_compressed_json_lines(tmp_path):
    """peS2o ships .json.gz files, which the parquet reader cannot open."""
    path = tmp_path / "part.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.writelines(json.dumps({"text": text, "extra": 1}) + "\n" for text in TEXTS)
    src = make({"config": None, "split": "train", "text_field": "text", "data_files": str(path)})
    out = sample_source(src, tmp_path / "out", max_docs=50)
    texts = read_sample(out).column("text").to_pylist()
    assert len(texts) == 50 and set(texts) <= set(TEXTS)
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert (manifest["files"], manifest["revision"]) == (["part.json.gz"], None)


def test_revision_in_the_sample_pins_the_repo(tmp_path, monkeypatch):
    seen = {}

    def builder(name, data_files):
        seen["name"], seen["files"] = name, data_files
        raise OSError("stop here")

    monkeypatch.setattr(sampler, "load_dataset_builder", builder)
    monkeypatch.setattr(sampler, "HfApi", lambda: pytest.fail("a pinned revision needs no lookup"))
    src = make({"config": None, "split": "train", "text_field": "text", "data_files": "v2/*.json.gz", "revision": REV})
    with pytest.raises(RuntimeError, match="stop here"):
        sample_source(src, tmp_path)
    assert seen == {"name": "json", "files": {"train": [f"hf://datasets/org/alpha@{REV}/v2/*.json.gz"]}}


def test_json_lines_sampling_is_deterministic(tmp_path, no_hub):
    for part in range(4):
        with gzip.open(tmp_path / f"part-{part}.json.gz", "wt", encoding="utf-8") as handle:
            handle.writelines(json.dumps({"text": text}) + "\n" for text in TEXTS[part * 50 : (part + 1) * 50])
    sample = {"config": None, "split": "train", "text_field": "text", "data_files": str(tmp_path / "*.json.gz")}

    def drawn(folder, seed):
        path = sample_source(make(sample), tmp_path / folder, seed=seed, max_docs=40)
        return read_sample(path)["text"].to_pylist()

    assert drawn("a", 7) == drawn("b", 7)
    assert drawn("c", 8) != drawn("a", 7)


@pytest.mark.parametrize("revision", ["main", "v2", REV[:12]])
def test_revision_must_be_a_commit_sha(tmp_path, revision, monkeypatch):
    monkeypatch.setattr(sampler, "load_dataset_builder", lambda *a, **k: pytest.fail("nothing should be opened"))
    src = make({"config": None, "split": "train", "text_field": "text", "revision": revision})
    with pytest.raises(ValueError, match="40-hex"):
        sample_source(src, tmp_path)


def test_revision_is_not_recorded_when_no_file_comes_from_the_repo(tmp_path, no_hub):
    src = local(tmp_path)
    src = replace(src, sample={**src.sample, "revision": REV})
    manifest = manifest_of(sample_source(src, tmp_path / "out", max_docs=3))
    assert manifest["revision"] is None


def test_lang_values_map_our_code_to_the_dataset_value(tmp_path, no_hub):
    src = local(tmp_path, texts=["one", "two", "three"], language=["Hindi", "English", "Hindi"])
    src = replace(src, sample={**src.sample, "lang_values": {"hi": "Hindi"}})
    path = sample_source(src, tmp_path / "out", lang="hi")
    assert sorted(read_sample(path).column("text").to_pylist()) == ["one", "three"]
    assert read_sample(path).column("lang").to_pylist() == ["hi", "hi"]
    with pytest.raises(ValueError, match="bn"):
        sample_source(src, tmp_path / "out", lang="bn")


def test_shuffle_buffer_can_be_set_and_is_recorded(tmp_path, no_hub):
    src = local(tmp_path)
    path = sample_source(src, tmp_path / "out", shuffle_buffer=3)
    assert manifest_of(path)["shuffle_buffer"] == 3
    assert manifest_of(sample_source(src, tmp_path / "other"))["shuffle_buffer"] == sampler.SHUFFLE_BUFFER


def test_text_files_with_bytes_that_are_not_utf8_are_still_read(tmp_path, monkeypatch, no_hub):
    path = tmp_path / "lines.txt"
    path.write_bytes(b"first line\nbad \xb9 byte\nlast line\n")
    real = sampler.load_dataset_builder
    monkeypatch.setattr(sampler, "load_dataset_builder",
                        lambda *args, **kwargs: real("text", data_files={"train": [str(path)]}))
    src = make({"config": None, "split": "train", "text_field": "text", "revision": REV})
    out = sample_source(src, tmp_path / "out")
    assert sorted(read_sample(out).column("text").to_pylist()) == ["bad \ufffd byte", "first line", "last line"]
    assert manifest_of(out)["reader"] == "text-lines/1"


def test_manifest_names_the_reader_of_parquet_rows(tmp_path, no_hub):
    assert manifest_of(sample_source(local(tmp_path), tmp_path / "out"))["reader"] == "parquet-rows/1"


def test_sample_reads_zst_jsonl(tmp_path, no_hub):
    """MADLAD-like JSON lines compressed with zstd sample like their plain twin."""
    lines = "".join(json.dumps({"text": text}) + "\n" for text in TEXTS)
    plain, packed = tmp_path / "part.jsonl", tmp_path / "zst" / "part.jsonl.zst"
    plain.write_text(lines, encoding="utf-8")
    packed.parent.mkdir()
    packed.write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))
    drawn = {}
    for path in (plain, packed):
        src = make({"config": None, "split": "train", "text_field": "text", "data_files": str(path)})
        drawn[path.suffix] = read_sample(sample_source(src, tmp_path / f"out{path.suffix}"))["text"].to_pylist()
    assert drawn[".zst"] == drawn[".jsonl"]
    assert sorted(drawn[".zst"]) == TEXTS


def test_templated_data_files_are_filled_with_the_language(tmp_path, no_hub):
    for code in ("hi", "bn"):
        folder = tmp_path / "data" / code
        folder.mkdir(parents=True)
        (folder / f"{code}_clean.jsonl").write_text(json.dumps({"text": f"{code} one"}) + "\n", encoding="utf-8")
    template = str(tmp_path / "data" / "{lang}" / "{lang}_clean.jsonl")
    src = make({"config": None, "split": "train", "text_field": "text", "data_files": template})
    path = sample_source(src, tmp_path / "out", lang="bn")
    table = read_sample(path)
    assert (table["text"].to_pylist(), table["lang"].to_pylist()) == (["bn one"], ["bn"])
    assert manifest_of(path)["files"] == ["bn_clean.jsonl"]
    with pytest.raises(ValueError, match="needs a lang"):
        sample_source(src, tmp_path / "out")
    with pytest.raises(ValueError, match=r"alpha.*'ta'"):  # not one of the source's languages
        sample_source(src, tmp_path / "out", lang="ta")


def test_templated_data_files_use_lang_codes(tmp_path, no_hub):
    (tmp_path / "hin_Deva.jsonl").write_text(json.dumps({"text": "x"}) + "\n", encoding="utf-8")
    sample = {"config": None, "split": "train", "text_field": "text", "data_files": str(tmp_path / "{lang}.jsonl"),
              "lang_codes": {"hi": "hin_Deva"}}
    path = sample_source(make(sample), tmp_path / "out", lang="hi")
    assert manifest_of(path)["files"] == ["hin_Deva.jsonl"]


@pytest.mark.parametrize("fetch", ["hplt", "pmindia"])
def test_sources_with_their_own_fetcher_are_not_sampled(tmp_path, fetch):
    src = make({"fetch": fetch, "data_files": "https://example.org/{lang}", "lang_codes": {"hi": "hi"}}, hf_id=None)
    with pytest.raises(ValueError, match="bda.fetch.extra"):
        sample_source(src, tmp_path, lang="hi")


def test_the_sample_block_sets_the_shuffle_buffer(tmp_path, no_hub):
    src = local(tmp_path)
    src = replace(src, sample={**src.sample, "shuffle_buffer": 150})
    assert manifest_of(sample_source(src, tmp_path / "default"))["shuffle_buffer"] == 150
    assert manifest_of(sample_source(src, tmp_path / "more", shuffle_buffer=151))["shuffle_buffer"] == 151
    with pytest.raises(ValueError, match=r"alpha.*shuffle_buffer of at least 150"):
        sample_source(src, tmp_path / "less", shuffle_buffer=149)
    assert not (tmp_path / "less").exists()
