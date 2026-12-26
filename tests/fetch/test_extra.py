import hashlib
import json
import random
import re
import unicodedata
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
import zstandard
from huggingface_hub import HfApi

from bda.atlas.registry import Source, load_registry
from bda.fetch import extra
from bda.fetch.sample import read_sample
from bda.filters import e5
from bda.proxy.pools import spread

ROOT = Path(__file__).parents[2]
ARMS = ROOT / "experiments" / "E6" / "arms.yaml"
REGISTRY = ROOT / "atlas" / "sources.yaml"
B0_POOLS = ROOT / "experiments" / "B0" / "results" / "pools.json"
E5_SLICES = ROOT / "experiments" / "E5" / "slices.yaml"

INDIC = ["hi", "bn", "mr", "te", "ta", "gu", "ur", "kn", "or", "ml", "pa", "as"]
ARM_KEYS = {"id", "source", "lane", "split", "languages", "target_slice", "fetch", "status", "licence", "included",
            "reason"}


def arms() -> list[dict]:
    return yaml.safe_load(ARMS.read_text(encoding="utf-8"))


def registry() -> dict[str, Source]:
    return {source.id: source for source in load_registry(REGISTRY)}


def manifest_of(parquet: Path) -> dict:
    return json.loads(parquet.with_suffix(".manifest.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------------------- the arm table


def test_arms_table_valid():
    sources = registry()
    slices = {row["name"] for row in json.loads(B0_POOLS.read_text())["shards"] if row["split"] == "eval"}
    assert len(slices) == 18
    table = arms()
    assert len({arm["id"] for arm in table}) == len(table)
    for arm in table:
        control = arm.get("role") == "control"
        assert set(arm) == ARM_KEYS | ({"role", "pack", "seed"} if control else set()), arm["id"]
        src = sources[arm["source"]]
        # the dilution control has B0's Indic source in its own packs, and no target slice
        name = arm["pack"] if control else src.id
        assert arm["id"] == f"E6-{name}"
        assert arm["lane"] == f"e6.{name}"
        assert (arm["status"], arm["licence"]) == (src.status, src.licence), arm["id"]
        assert arm["target_slice"] in ({None} if control else slices | {"indic_mean", "pooled"}), arm["id"]
        assert arm["reason"]
        if not arm["included"]:
            continue
        assert arm["split"] in ("alpha0.3", "natural", "single", "pairs"), arm["id"]
        assert arm["fetch"] in ("sample", "hf_files", "hplt", "pmindia", "indian_english"), arm["id"]
        assert arm["languages"] and set(arm["languages"]) <= {*INDIC, "en"}, arm["id"]
        assert arm["status"] in ("green", "amber"), arm["id"]
    assert sum(arm["included"] for arm in table) == 15  # 14 sources and the control


def test_arms_table_excludes_only_the_uncleared_sources():
    assert {arm["source"] for arm in arms() if not arm["included"]} == {"project-madurai", "nptel"}


def test_arm_fetchers_have_what_they_need_in_the_registry():
    sources = registry()
    for arm in arms():
        if not arm["included"] or arm["fetch"] == "indian_english":
            continue
        src = sources[arm["source"]]
        assert src.sample is not None, arm["id"]
        assert src.sample.get("fetch", "sample") == arm["fetch"], arm["id"]
        if arm["fetch"] in ("hplt", "pmindia"):
            assert set(arm["languages"]) <= set(src.sample["lang_codes"]), arm["id"]
        elif arm["split"] == "alpha0.3":
            for key in ("lang_configs", "lang_splits", "lang_values"):
                assert set(arm["languages"]) <= set(src.sample.get(key, arm["languages"])), (arm["id"], key)


def test_sansad_languages_are_the_column_s_own_values():
    """The Hub files say en, hi and en+hi: a lang_values of English and Hindi matched no row."""
    assert "lang_values" not in registry()["sansad-debates"].sample


def test_registry_hplt_codes_are_the_fetchers():
    assert registry()["hplt-3"].sample["lang_codes"] == extra.HPLT_CODES


def test_indian_english_block_is_e5s():
    e5 = yaml.safe_load(E5_SLICES.read_text(encoding="utf-8"))
    assert {key: e5["english"][key] for key in extra.FINEWEB} == extra.FINEWEB
    assert (extra.E5_SEED, extra.E5_INTERLEAVE) == (e5["seed"], e5["english"].get("interleave", 4))


# ------------------------------------------------------------------------------------------------------ hf_file_subset


def subset_source(tmp_path, **changes) -> Source:
    """Ten parquet files; file i holds three Hindi and two English rows naming i."""
    for i in range(10):
        language = ["Hindi", "English", "Hindi", "English", "Hindi"]
        texts = [f"file {i} row {j}" for j in range(5)]
        pq.write_table(pa.table({"text": texts, "language": language}), tmp_path / f"part-{i:02d}.parquet")
    sample = {"config": "all", "split": "train", "text_field": "text", "lang_field": "language",
              "lang_values": {"hi": "Hindi", "en": "English"}, "data_files": str(tmp_path / "part-*.parquet"),
              "fetch": "hf_files", "files": 3, "revision": "a" * 40, **changes}
    return Source(id="subset", name="Subset", url="https://example.org", hf_id="org/subset", licence="CC0-1.0",
                  gated="no", origin="ocr", stages=("PT",), status="green", reason="r", course_ref=None,
                  languages=("hi", "en"), sample=sample)


def test_hf_file_subset_spreads_and_filters(tmp_path):
    src = subset_source(tmp_path)
    path = extra.hf_file_subset(src, tmp_path / "out", files=3, lang="hi", max_chars=10**6)
    assert path == tmp_path / "out" / "subset.hi.parquet"
    manifest = manifest_of(path)
    assert manifest["files"] == ["part-01.parquet", "part-05.parquet", "part-08.parquet"]  # pools.spread
    assert manifest["files"] == spread([f"part-{i:02d}.parquet" for i in range(10)], 3)
    table = read_sample(path)
    assert sorted(table["text"].to_pylist()) == [f"file {i} row {j}" for i in (1, 5, 8) for j in (0, 2, 4)]
    assert set(table["lang"].to_pylist()) == {"hi"}
    assert (manifest["rows"], manifest["lang"], manifest["revision"]) == (9, "hi", None)
    assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    first = table["text"][0].as_py()
    assert table["doc_id"][0].as_py() == hashlib.sha256(f"subset\x00{first}".encode()).hexdigest()[:16]


def test_hf_file_subset_takes_from_every_file_before_the_cap(tmp_path):
    src = subset_source(tmp_path)
    size = len("file 0 row 0")
    path = extra.hf_file_subset(src, tmp_path / "out", files=3, lang=None, max_chars=6 * size)
    texts = read_sample(path)["text"].to_pylist()
    assert sorted(texts) == [f"file {i} row {j}" for i in (1, 5, 8) for j in (0, 1)]


def test_hf_file_subset_is_deterministic_and_takes_all_when_fewer_files(tmp_path):
    src = subset_source(tmp_path)
    one = extra.hf_file_subset(src, tmp_path / "a", files=20, lang=None, max_chars=10**6)
    two = extra.hf_file_subset(src, tmp_path / "b", files=20, lang=None, max_chars=10**6)
    assert len(manifest_of(one)["files"]) == 10
    assert manifest_of(one)["sha256"] == manifest_of(two)["sha256"]
    assert read_sample(one).num_rows == 50


def test_hf_file_subset_needs_a_lang_field_to_filter(tmp_path):
    src = subset_source(tmp_path)
    plain = {k: v for k, v in src.sample.items() if k not in ("lang_field", "lang_values")}
    with pytest.raises(ValueError, match="lang_field"):
        extra.hf_file_subset(Source(**{**src.__dict__, "sample": plain}), tmp_path / "out", files=3, lang="hi",
                             max_chars=100)


def mixed_source(tmp_path) -> Source:
    """Two files whose language column is Sansad's: en, hi and en+hi."""
    for i in range(2):
        language = ["en", "hi", "en+hi", "en+hi"]
        pq.write_table(pa.table({"text": [f"{i} {lang} {j}" for j, lang in enumerate(language)], "language": language}),
                       tmp_path / f"mixed-{i}.parquet")
    sample = {"config": "all", "split": "train", "text_field": "text", "lang_field": "language",
              "data_files": str(tmp_path / "mixed-*.parquet"), "fetch": "hf_files", "files": 2, "revision": "a" * 40}
    return Source(id="mixed", name="Mixed", url="https://example.org", hf_id="org/mixed", licence="CC0-1.0",
                  gated="no", origin="ocr", stages=("PT",), status="green", reason="r", course_ref=None,
                  languages=("hi", "en"), sample=sample)


def test_hf_file_subset_natural_split_keeps_each_rows_language(tmp_path):
    path = extra.hf_file_subset(mixed_source(tmp_path), tmp_path / "out", files=2, lang=None, max_chars=10**6)
    table = read_sample(path)
    assert table.num_rows == 8
    for text, lang in zip(table["text"].to_pylist(), table["lang"].to_pylist(), strict=True):
        assert lang == ("en" if text.split()[1] == "en" else "hi"), text  # R-M4-4: en+hi holds Hindi
    assert manifest_of(path)["lang"] is None


@pytest.mark.parametrize(("lang", "values"), [("hi", {"hi", "en+hi"}), ("en", {"en"})])
def test_hf_file_subset_puts_mixed_rows_with_hindi(tmp_path, lang, values):
    path = extra.hf_file_subset(mixed_source(tmp_path), tmp_path / "out", files=2, lang=lang, max_chars=10**6)
    table = read_sample(path)
    assert {text.split()[1] for text in table["text"].to_pylist()} == values
    assert set(table["lang"].to_pylist()) == {lang}


# ----------------------------------------------------------------------------------------------------------------- HPLT


def hplt_fixture(tmp_path, count: int = 20, docs: int = 3) -> Path:
    urls = []
    for i in range(count):
        shard = tmp_path / f"{i:02d}.jsonl.zst"
        lines = "".join(json.dumps({"text": f"shard {i:02d} doc {j}", "lang": ["hin_Deva"]}) + "\n"
                        for j in range(docs))
        shard.write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))
        urls.append(str(shard))
    map_file = tmp_path / "hin_Deva.map"
    map_file.write_text("\n".join(urls) + "\n", encoding="utf-8")
    return map_file


def test_hplt_spread_over_map(tmp_path):
    map_file = hplt_fixture(tmp_path)
    size = len("shard 00 doc 0")  # just what the chosen files hold, so that no other is read
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=8, max_chars=24 * size, map_url=str(map_file))
    assert path == tmp_path / "out" / "hplt-3.hi.parquet"
    manifest = manifest_of(path)
    picked = [f"{i:02d}.jsonl.zst" for i in (1, 3, 6, 8, 11, 13, 16, 18)]  # pools.spread: evenly, not only the ends
    assert manifest["files"] == [str(Path(u).name) for u in picked]
    assert manifest["map_sha256"] == hashlib.sha256(map_file.read_bytes()).hexdigest()
    table = read_sample(path)
    assert table.num_rows == 24
    assert {text.split()[1] for text in table["text"].to_pylist()} == {f"{i:02d}" for i in (1, 3, 6, 8, 11, 13, 16, 18)}
    first = table["text"][0].as_py()
    assert table["doc_id"][0].as_py() == hashlib.sha256(f"hplt-3\x00{first}".encode()).hexdigest()[:16]
    assert set(table["lang"].to_pylist()) == {"hi"}
    assert set(table["source_id"].to_pylist()) == {"hplt-3"}


def test_hplt_takes_an_equal_quota_of_every_shard(tmp_path):
    map_file = hplt_fixture(tmp_path, count=4)
    size = len("shard 00 doc 0")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=4, max_chars=8 * size, map_url=str(map_file))
    assert sorted(read_sample(path)["text"].to_pylist()) == [f"shard {i:02d} doc {j}" for i in range(4) for j in (0, 1)]


def test_hplt_fewer_files_than_shards(tmp_path):
    """HPLT 3.0 has six files for each of our languages: all of them are read, none twice."""
    map_file = hplt_fixture(tmp_path, count=6)
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=10**6, map_url=str(map_file))
    assert len(manifest_of(path)["files"]) == 6
    assert read_sample(path).num_rows == 18


def test_hplt_records_each_shard_and_the_shortfall(tmp_path):
    map_file = hplt_fixture(tmp_path, count=2)
    size = len("shard 00 doc 0")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=2, max_chars=10 * size, map_url=str(map_file))
    manifest = manifest_of(path)
    assert sorted((s["file"], s["rows"], s["chars"]) for s in manifest["shards"]) == [
        ("00.jsonl.zst", 3, 3 * size), ("01.jsonl.zst", 3, 3 * size)]
    assert manifest["short_by_chars"] == 4 * size


@pytest.mark.parametrize("content", [b"", zstandard.ZstdCompressor().compress(b"")], ids=["no-bytes", "no-lines"])
def test_hplt_refuses_an_empty_response(tmp_path, content):
    shard = tmp_path / "00.jsonl.zst"
    shard.write_bytes(content)
    (tmp_path / "hin_Deva.map").write_text(f"{shard}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty response"):
        extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=100, map_url=str(tmp_path / "hin_Deva.map"))


def test_hplt_refuses_a_map_that_is_not_the_pinned_one(tmp_path, monkeypatch):
    map_file = hplt_fixture(tmp_path, count=2)
    digest = hashlib.sha256(map_file.read_bytes()).hexdigest()
    monkeypatch.setattr(extra, "_zst_lines", lambda url: pytest.fail("no shard should be read"))
    with pytest.raises(ValueError, match="sha256"):
        extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=100, map_url=str(map_file), map_sha256="0" * 64)
    # the server's map is checked against the pin without being asked
    monkeypatch.setattr(extra, "fetch_bounded", lambda url, max_bytes: map_file.read_bytes())
    assert digest != extra.HPLT_MAP_SHA256["hin_Deva"]
    with pytest.raises(ValueError, match="sha256"):
        extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=100)
    with pytest.raises(ValueError, match="no pinned map"):
        extra.hplt_sample("npi_Deva", tmp_path / "out", max_chars=100)


def test_every_hplt_language_has_a_pinned_map():
    assert set(extra.HPLT_MAP_SHA256) == set(extra.HPLT_CODES.values())
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in extra.HPLT_MAP_SHA256.values())


def test_hplt_reads_every_zstd_frame(tmp_path):
    shard = tmp_path / "00.jsonl.zst"
    frame = zstandard.ZstdCompressor().compress
    shard.write_bytes(b"".join(frame((json.dumps({"text": f"frame {i}"}) + "\n").encode()) for i in range(3)))
    (tmp_path / "hin_Deva.map").write_text(f"{shard}\n", encoding="utf-8")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=10**6, map_url=str(tmp_path / "hin_Deva.map"))
    assert read_sample(path)["text"].to_pylist() == ["frame 0", "frame 1", "frame 2"]


def test_hplt_streams_over_http(tmp_path):
    """The real server is read with the standard library: fsspec's http filesystem needs aiohttp, which is not ours."""
    shards = tmp_path / "served"
    shards.mkdir()
    (shards / "a.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(b'{"text": "over http"}\n'))
    handler = partial(SimpleHTTPRequestHandler, directory=str(shards))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        (shards / "hin_Deva.map").write_text(f"{base}/a.jsonl.zst\n", encoding="utf-8")
        try:
            path = extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=100, map_url=f"{base}/hin_Deva.map")
        finally:
            server.shutdown()
    assert read_sample(path)["text"].to_pylist() == ["over http"]


# -------------------------------------------------------------------------------------------------------------- PMIndia


def test_pmindia_documents_pairs(tmp_path):
    tsv = tmp_path / "pmindia.v1.hi-en.tsv"
    tsv.write_text("".join(f"english {i}\tहिन्दी {i}\n" for i in range(70)), encoding="utf-8")
    documents = list(extra.pmindia_documents(tsv, "hi"))
    assert [len(text.split("\n")) // 2 for _, text in documents] == [32, 32, 6]
    lines = [line for _, text in documents for line in text.split("\n")]
    assert lines[0::2] == [f"english {i}" for i in range(70)]
    assert lines[1::2] == [f"हिन्दी {i}" for i in range(70)]
    for doc_id, text in documents:
        assert doc_id == hashlib.sha256(f"pmindia\x00{text}".encode()).hexdigest()[:16]


def test_pmindia_documents_skips_unaligned_lines_and_normalises(tmp_path):
    decomposed = unicodedata.normalize("NFD", "क़लम")
    tsv = tmp_path / "x.tsv"
    tsv.write_bytes(f"a\t{decomposed}\r\nno tab\n\tक\nb\t\nc\tख\rग\n".encode())
    ((_, text),) = extra.pmindia_documents(tsv, "hi", pairs_per_doc=32)
    assert text == f"a\n{unicodedata.normalize('NFC', decomposed)}\nc\nख\rग"


def test_pmindia_documents_refuses_swapped_columns(tmp_path):
    tsv = tmp_path / "x.tsv"
    tsv.write_text("हिन्दी\tenglish\n", encoding="utf-8")
    with pytest.raises(ValueError, match="second column"):
        list(extra.pmindia_documents(tsv, "hi"))


# ------------------------------------------------------------------------------------------------------- Indian English


def fineweb(tmp_path, files: int = 8, rows: int = 6) -> dict:
    """A local FineWeb-like repo: even rows are on a .in host, and every file holds its own texts."""
    folder = tmp_path / "repo" / "sample"
    folder.mkdir(parents=True)
    for i in range(files):
        urls = [f"https://site{j}.co.in/{i}" if j % 2 == 0 else f"https://site{j}.com/{i}" for j in range(rows)]
        pq.write_table(pa.table({"text": [f"page {i} {j}" for j in range(rows)], "url": urls}),
                       folder / f"{i:03d}.parquet")
    return {"hf_id": "HuggingFaceFW/fineweb", "revision": "b" * 40, "files": "sample/*.parquet",
            "root": str(tmp_path / "repo")}


def e5_id(text: str) -> str:
    """The id E5 gives the text in its English slices, by E5's own code."""
    return e5._document("fineweb", text, "en_indian", "en", "web")["doc_id"]


def test_indian_english_excludes_e5_ids(tmp_path):
    block = fineweb(tmp_path)
    all_ids = extra.indian_english_docs(tmp_path / "all", exclude_ids=set(), tokens=10**6, block=block)
    texts = read_sample(all_ids)["text"].to_pylist()
    assert texts and all(int(text.split()[2]) % 2 == 0 for text in texts)  # .in hosts only
    excluded = {e5_id(text) for text in texts[::3]}  # E5's doc id scheme, not the arm's
    path = extra.indian_english_docs(tmp_path / "out", exclude_ids=excluded, tokens=10**6, block=block)
    table = read_sample(path)
    assert excluded.isdisjoint(table["doc_id"].to_pylist())
    assert table.num_rows == len(texts) - len(excluded)
    assert set(table["source_id"].to_pylist()) == {"fineweb"} and set(table["lang"].to_pylist()) == {"en"}
    assert table["doc_id"][0].as_py() == e5_id(table["text"][0].as_py())
    assert manifest_of(path)["excluded"] == len(excluded)


def test_indian_english_reads_none_of_e5s_files(tmp_path):
    block = fineweb(tmp_path)
    names = [f"sample/{i:03d}.parquet" for i in range(8)]
    used = extra.e5_files(names)
    assert len(used) == 4
    path = extra.indian_english_docs(tmp_path / "out", exclude_ids=set(), tokens=10**6, block=block)
    manifest = manifest_of(path)
    assert set(manifest["files"]).isdisjoint(used)
    assert set(manifest["files"]) | set(used) == set(names)
    pages = {int(text.split()[1]) for text in read_sample(path)["text"].to_pylist()}
    assert pages == {int(Path(name).stem) for name in set(names) - set(used)}


def test_indian_english_stops_at_the_tokens(tmp_path):
    block = fineweb(tmp_path)
    size = len("page 0 0")
    path = extra.indian_english_docs(tmp_path / "out", exclude_ids=set(), tokens=5, block=block,
                                     chars_per_token=float(size))
    assert read_sample(path).num_rows == 5
    manifest = manifest_of(path)
    assert (manifest["rows"], manifest["short_by_chars"]) == (5, 0)
    short = extra.indian_english_docs(tmp_path / "short", exclude_ids=set(), tokens=10**6, block=block)
    assert manifest_of(short)["short_by_chars"] > 0


def test_indian_english_stops_at_max_bytes(tmp_path):
    block = fineweb(tmp_path)
    path = extra.indian_english_docs(tmp_path / "out", exclude_ids=set(), tokens=10**6, block=block, max_bytes=1)
    manifest = manifest_of(path)
    assert (manifest["max_bytes"], manifest["rows_scanned"], manifest["rows"]) == (1, 1, 1)
    assert manifest["bytes_read"] > 0 and manifest["short_by_chars"] > 0
    assert len(manifest["files"]) == 1
    whole = extra.indian_english_docs(tmp_path / "all", exclude_ids=set(), tokens=10**6, block=block)
    assert manifest_of(whole)["max_bytes"] == extra.INDIAN_ENGLISH_MAX_BYTES
    assert manifest_of(whole)["rows_scanned"] == 24


def test_e5_english_ids(tmp_path):
    for name in ("en_global", "en_indian"):
        pq.write_table(pa.table({"doc_id": [f"{name}-1", f"{name}-2"]}), tmp_path / f"{name}.parquet")
    spare = tmp_path / "spare_ids.json"
    spare.write_text(json.dumps({"seed": 1, "en_global": ["s1"], "en_indian": ["s2"]}), encoding="utf-8")
    assert extra.e5_english_ids(tmp_path, spare) == {"en_global-1", "en_global-2", "en_indian-1", "en_indian-2",
                                                     "s1", "s2"}


# -------------------------------------------------------------------------------------------------------- fetch_bounded


class _Server(BaseHTTPRequestHandler):
    """``/plain`` ignores Range; ``/range`` honours it; ``/short`` promises more than it sends; ``/unsized`` gives no
    length."""

    body = bytes(range(200))

    def do_GET(self):
        wanted = self.headers.get("Range")
        data, status = self.body, 200
        if self.path == "/range" and wanted:
            first, last = map(int, wanted.removeprefix("bytes=").split("-"))
            data, status = self.body[first : last + 1], 206
        self.send_response(status)
        if self.path != "/unsized":
            self.send_header("Content-Length", str(len(data) + (50 if self.path == "/short" else 0)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    with ThreadingHTTPServer(("127.0.0.1", 0), _Server) as httpd:
        Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
        httpd.shutdown()


def test_fetch_bounded_reads_a_whole_file_within_the_cap(server, tmp_path):
    for name in ("plain", "unsized"):
        assert extra.fetch_bounded(f"{server}/{name}", 200) == _Server.body
    path = tmp_path / "local"
    path.write_bytes(b"abc")
    assert extra.fetch_bounded(str(path), 3) == b"abc"


@pytest.mark.parametrize(("name", "about"), [("plain", "Content-Length"), ("unsized", "more than")])
def test_fetch_bounded_refuses_a_file_over_the_cap(server, name, about):
    with pytest.raises(ValueError, match=about):
        extra.fetch_bounded(f"{server}/{name}", 199)


def test_fetch_bounded_refuses_a_truncated_file(server):
    with pytest.raises(ValueError, match="truncated"):
        extra.fetch_bounded(f"{server}/short", 1000)


def test_fetch_bounded_prefix_needs_a_206(server):
    assert extra.fetch_bounded(f"{server}/range", 10, prefix=True) == _Server.body[:10]
    with pytest.raises(ValueError, match="206"):
        extra.fetch_bounded(f"{server}/plain", 10, prefix=True)


# ------------------------------------------------------------------------------------------------------------- the net


@pytest.mark.net
def test_sources_reachable():
    """Every Hub arm resolves at its pinned revision."""
    sources, api = registry(), HfApi()
    for arm in arms():
        src = sources[arm["source"]]
        if not arm["included"] or arm["fetch"] not in ("sample", "hf_files"):
            continue
        assert api.dataset_info(src.hf_id, revision=src.sample["revision"]).sha == src.sample["revision"], arm["id"]
    block = extra.FINEWEB
    assert api.dataset_info(block["hf_id"], revision=block["revision"]).sha == block["revision"]


def test_hplt_a_cap_is_not_a_shortfall(tmp_path):
    """A shard stops before the document that would pass its share: that is not a file that ran out."""
    map_file = hplt_fixture(tmp_path, count=2)
    size = len("shard 00 doc 0")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=2, max_chars=4 * size + 5, map_url=str(map_file))
    manifest = manifest_of(path)
    assert manifest["short_by_chars"] == 0
    assert [shard["short_by_chars"] for shard in manifest["shards"]] == [0, 0]


def test_hplt_records_a_shard_that_ran_out_even_if_later_ones_made_it_up(tmp_path):
    names = [str(tmp_path / "00.jsonl.zst"), str(tmp_path / "01.jsonl.zst")]
    order = list(names)
    random.Random(1234).shuffle(order)  # hplt_sample's order with its default seed
    for path, count in zip(order, (1, 20), strict=True):  # the file that runs out is read first
        lines = "".join(json.dumps({"text": f"shard 00 doc {j % 10}"}) + "\n" for j in range(count))
        Path(path).write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))
    map_file = tmp_path / "hin_Deva.map"
    map_file.write_text("\n".join(names) + "\n", encoding="utf-8")
    size = len("shard 00 doc 0")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=2, max_chars=12 * size, map_url=str(map_file))
    manifest = manifest_of(path)
    assert manifest["short_by_chars"] == 0  # the whole draw is filled
    assert [shard["short_by_chars"] for shard in manifest["shards"]] == [5 * size, 0]


def test_hf_file_subset_says_whether_the_cap_stopped_it(tmp_path):
    src = subset_source(tmp_path)
    capped = extra.hf_file_subset(src, tmp_path / "a", files=3, lang=None, max_chars=40)
    whole = extra.hf_file_subset(src, tmp_path / "b", files=3, lang=None, max_chars=10**6)
    assert manifest_of(capped)["capped"] is True and manifest_of(whole)["capped"] is False


def test_pmindia_download_records_the_sha256_and_keeps_the_file(tmp_path, monkeypatch):
    served = tmp_path / "pmindia.v1.hi-en.tsv"
    served.write_bytes(b"a\tb\n")
    path, record = extra.pmindia_download(str(served), tmp_path / "raw")
    assert path == tmp_path / "raw" / served.name and path.read_bytes() == b"a\tb\n"
    assert record == {"source_id": "pmindia", "url": served.name, "bytes": 4,
                      "sha256": hashlib.sha256(b"a\tb\n").hexdigest()}
    monkeypatch.setattr(extra, "fetch_bounded", lambda *a, **k: pytest.fail("downloaded again"))
    assert extra.pmindia_download(str(served), tmp_path / "raw") == (path, record)


def test_pmindia_download_is_bounded(tmp_path):
    served = tmp_path / "big.tsv"
    served.write_bytes(b"x" * 11)
    with pytest.raises(ValueError, match="more than"):
        extra.pmindia_download(str(served), tmp_path / "raw", max_bytes=10)
    assert not (tmp_path / "raw" / "big.tsv").exists()


def test_the_indian_english_slice_is_built_and_green():
    """R-M4-8: built from FineWeb pages by our .in filter."""
    source = registry()["indian-english-slice"]
    assert (source.status, source.licence) == ("green", "ODC-By-1.0")
    reason = " ".join(source.reason.split())
    assert "proxy" in reason and "built in E6 from FineWeb (ODC-By), 26 Dec 2026" in reason


def test_hplt_records_how_many_files_it_was_asked_for(tmp_path):
    map_file = hplt_fixture(tmp_path, count=6)
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=10**6, map_url=str(map_file))
    assert manifest_of(path)["files_wanted"] == extra.HPLT_SHARDS == 8


# ----------------------------------------------------------------------------- HPLT: a short file (R-M4-13)


def numbered_shard(path: str | Path, tag: str, count: int) -> None:
    lines = "".join(json.dumps({"text": f"shard {tag} doc {j:02d}"}) + "\n" for j in range(count))
    Path(path).write_bytes(zstandard.ZstdCompressor().compress(lines.encode()))


DOC = len("shard 00 doc 00")


def two_shards(tmp_path, counts: tuple[int, int]) -> tuple[list[str], Path]:
    """A map of two files; ``counts`` are the documents of the file read first and of the one read second."""
    names = [str(tmp_path / "00.jsonl.zst"), str(tmp_path / "01.jsonl.zst")]
    order = list(names)
    random.Random(1234).shuffle(order)  # hplt_sample's order with its default seed
    for tag, (path, count) in enumerate(zip(order, counts, strict=True)):
        numbered_shard(path, f"{tag:02d}", count)
    map_file = tmp_path / "hin_Deva.map"
    map_file.write_text("\n".join(names) + "\n", encoding="utf-8")
    return [Path(name).name for name in order], map_file


def draw_two(tmp_path, map_file, max_docs: int) -> tuple[dict, list[str]]:
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=2, max_chars=max_docs * DOC, map_url=str(map_file))
    return manifest_of(path), read_sample(path)["text"].to_pylist()


def test_hplt_a_file_that_ran_out_is_read_twice_and_made_up_by_the_next(tmp_path):
    (short, long), map_file = two_shards(tmp_path, (1, 20))
    manifest, texts = draw_two(tmp_path, map_file, 12)
    assert manifest["short_by_chars"] == 0 and len(texts) == 12 == len(set(texts))
    assert [(s["file"], s["rows"], s["tries"]) for s in manifest["shards"]] == [(short, 1, 2), (long, 11, 1)]
    assert manifest["shards_used"] == [short, long]
    assert manifest["replacements"] == [
        {"file": short, "short_by_chars": 5 * DOC, "reason": "the file ran out (read twice)", "made_up_by": [long]}]


def test_hplt_when_the_last_file_runs_out_an_earlier_one_is_read_on(tmp_path):
    (long, short), map_file = two_shards(tmp_path, (20, 1))
    manifest, texts = draw_two(tmp_path, map_file, 12)
    assert manifest["short_by_chars"] == 0 and len(texts) == 12 == len(set(texts))  # nothing taken twice
    assert [(s["file"], s["rows"]) for s in manifest["shards"]] == [(long, 6), (short, 1), (long, 5)]
    assert manifest["shards_used"] == [long, short, long]
    assert manifest["replacements"][0]["made_up_by"] == [long]


def test_hplt_the_extra_file_is_an_unread_one_first(tmp_path):
    map_file = hplt_fixture(tmp_path, count=6, docs=3)
    size = len("shard 00 doc 0")
    path = extra.hplt_sample("hin_Deva", tmp_path / "out", shards=2, max_chars=8 * size, map_url=str(map_file))
    manifest = manifest_of(path)
    assert manifest["short_by_chars"] == 0 and read_sample(path).num_rows == 8
    assert len(manifest["shards_used"]) == 3 and manifest["shards_used"][2] not in manifest["files"]


def test_hplt_short_stays_when_no_file_can_make_it_up(tmp_path):
    _, map_file = two_shards(tmp_path, (3, 3))
    manifest, texts = draw_two(tmp_path, map_file, 10)
    assert (manifest["short_by_chars"], len(texts)) == (4 * DOC, 6)
    assert [s["tries"] for s in manifest["shards"]] == [2, 2]
    assert [r["made_up_by"] for r in manifest["replacements"]] == [[], []]


def test_hplt_a_cut_stream_is_read_again(tmp_path, monkeypatch):
    (first, second), map_file = two_shards(tmp_path, (20, 20))
    real, reads = extra._zst_lines, []

    def cut_once(url):
        reads.append(Path(url).name)
        for number, row in enumerate(real(url)):
            if len(reads) == 1 and number == 2:
                raise ValueError("cut stream")
            yield row

    monkeypatch.setattr(extra, "_zst_lines", cut_once)
    manifest, texts = draw_two(tmp_path, map_file, 12)
    assert reads == [first, first, second] and len(texts) == 12 == len(set(texts))
    assert [s["tries"] for s in manifest["shards"]] == [2, 1]
    assert manifest["short_by_chars"] == 0 and manifest["replacements"] == []


def test_hplt_a_response_cut_both_times_fails(tmp_path):
    body = zstandard.ZstdCompressor().compress(b'{"text": "all that came"}\n')
    served: list[str] = []

    class Cut(BaseHTTPRequestHandler):
        def do_GET(self):
            served.append(self.path)
            data = f"http://127.0.0.1:{self.server.server_address[1]}/a.jsonl.zst\n".encode()
            missing = 0
            if not self.path.endswith(".map"):
                data, missing = body, 100  # the server promises more than it sends
            self.send_response(200)
            self.send_header("Content-Length", str(len(data) + missing))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Cut) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with pytest.raises(RuntimeError, match="cut stream"):
                extra.hplt_sample("hin_Deva", tmp_path / "out", max_chars=10**6,
                                  map_url=f"http://127.0.0.1:{server.server_address[1]}/hin_Deva.map")
        finally:
            server.shutdown()
    assert served.count("/a.jsonl.zst") == 2
    assert not list((tmp_path / "out").glob("*.parquet"))
