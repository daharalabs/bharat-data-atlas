import hashlib
import json
import shutil
import unicodedata
from datetime import datetime
from itertools import pairwise

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from bda.proxy import shards
from bda.proxy.shards import discover_shards, open_shard, shard_set_sha256, verify_shard, write_shard

SUFFIXES = (".bin", ".docs.parquet", ".idx.npy", ".json")
DOCS = [("d0", "the quick brown fox"), ("d1", "আমি বাংলায় গান গাই।"), ("d2", "def f(x):\n    return x\n")]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(tokenizer, stem, docs=DOCS, **kwargs):
    args = {"pack_id": stem.name, "lane": "indic", "split": "train", "source_id": "fineweb-2", "lang": "hi"}
    return write_shard(docs, tokenizer, stem, **(args | kwargs))


def manifest_of(info):
    return json.loads(info.stem.with_name(info.stem.name + ".json").read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


IDENTITY = ("schema", "split", "pack_id", "lane", "slice", "tokenizer_sha256", "vocab_size", "eos_id",
            "token_count", "doc_count", "bin_sha256", "docs_sha256")


def encode(tokenizer_path, text):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.encode_special_tokens = True
    return tokenizer.encode(text, add_special_tokens=False).ids


def test_roundtrip_tokens_and_offsets(tiny_tokenizer, tmp_path):
    stem = tmp_path / "out" / "fineweb-2.hi"  # pack ids have dots
    sources = [{"manifest_sha256": "a" * 64, "revision": "b" * 40}]
    info = write(tiny_tokenizer, stem, sources=sources)
    eos = Tokenizer.from_file(str(tiny_tokenizer)).token_to_id("<|endoftext|>")
    expected = [encode(tiny_tokenizer, text) + [eos] for _, text in DOCS]

    assert sorted(p.name for p in stem.parent.iterdir()) == [f"fineweb-2.hi{suffix}" for suffix in SUFFIXES]
    tokens, offsets = open_shard(info)
    assert isinstance(tokens, np.memmap) and tokens.dtype == np.dtype("<u2")
    assert offsets.dtype == np.int64 and offsets.tolist() == np.cumsum([0] + [len(e) for e in expected]).tolist()
    assert [tokens[a:b].tolist() for a, b in pairwise(offsets)] == expected
    raw = (stem.parent / "fineweb-2.hi.bin").read_bytes()
    assert raw == b"".join(i.to_bytes(2, "little") for document in expected for i in document)

    table = pq.read_table(stem.parent / "fineweb-2.hi.docs.parquet")
    assert table.schema.names == ["doc_id", "n_tokens", "n_bytes", "source_id", "lang"]
    assert table.schema.types == [pa.string(), pa.int32(), pa.int64(), pa.string(), pa.string()]
    assert table["doc_id"].to_pylist() == ["d0", "d1", "d2"]
    assert table["n_tokens"].to_pylist() == [len(e) for e in expected]
    assert set(table["source_id"].to_pylist()) == {"fineweb-2"} and set(table["lang"].to_pylist()) == {"hi"}

    manifest = manifest_of(info)
    identity = hashlib.sha256(canonical({key: manifest[key] for key in IDENTITY})).hexdigest()
    columns = ("doc_id", "n_tokens", "n_bytes", "source_id", "lang")
    lines = b"".join(canonical([row[name] for name in columns]) + b"\n" for row in table.to_pylist())
    created = manifest.pop("created_utc")
    assert created.endswith("+00:00")
    assert manifest == {
        "schema": "bda-shard-v1", "pack_id": "fineweb-2.hi", "lane": "indic", "split": "train", "slice": None,
        "tokenizer_sha256": sha256(tiny_tokenizer),
        "vocab_size": Tokenizer.from_file(str(tiny_tokenizer)).get_vocab_size(with_added_tokens=True),
        "eos_id": eos, "token_count": sum(map(len, expected)), "doc_count": 3,
        "bin_sha256": sha256(stem.parent / "fineweb-2.hi.bin"), "docs_sha256": hashlib.sha256(lines).hexdigest(),
        "sources": sources, "skipped_empty": 0,
    }
    assert info.stem == stem and (info.pack_id, info.lane, info.split, info.slice) == (
        "fineweb-2.hi", "indic", "train", None)
    assert (info.token_count, info.doc_count) == (manifest["token_count"], 3)
    assert info.tokenizer_sha256 == manifest["tokenizer_sha256"]
    assert info.manifest_sha256 == identity


def test_n_bytes_is_utf8_of_nfc_text(tiny_tokenizer, tmp_path):
    docs = [
        ("bn", unicodedata.normalize("NFD", "কোথায় যাচ্ছ বড়ো \u09dc")),
        ("emoji", "🇮🇳 👩\u200d💻 1️⃣ 😀 cafe\u0301"),
        ("code", "def f(x):\r\n\treturn {'a': x[0] >= 3.14}  # ok\n\n"),
    ]
    info = write(tiny_tokenizer, tmp_path / "s", docs)
    expected = [unicodedata.normalize("NFC", text).encode() for _, text in docs]
    assert pq.read_table(tmp_path / "s.docs.parquet")["n_bytes"].to_pylist() == [len(e) for e in expected]
    tokenizer = Tokenizer.from_file(str(tiny_tokenizer))
    tokens, offsets = open_shard(info)
    for number, text in enumerate(expected):
        ids = tokens[offsets[number]:offsets[number + 1] - 1].tolist()
        assert tokenizer.decode(ids, skip_special_tokens=False).encode() == text


def test_special_token_text_in_a_document_is_text(tiny_tokenizer, tmp_path):
    text = "ends with <|endoftext|> or <|pad|>, it says"
    info = write(tiny_tokenizer, tmp_path / "s", [("d", text)])
    tokenizer = Tokenizer.from_file(str(tiny_tokenizer))
    specials = [tokenizer.token_to_id(name) for name in ("<|endoftext|>", "<|pad|>")]
    tokens, _ = open_shard(info)
    assert [i for i in tokens.tolist() if i in specials] == [specials[0]]  # the end of the document only
    assert tokens[-1] == specials[0]
    assert pq.read_table(tmp_path / "s.docs.parquet")["n_bytes"].to_pylist() == [len(text)]


def test_refuses_ids_above_uint16(tmp_path):
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = 70_000
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|endoftext|>"])
    assert tokenizer.token_to_id("<|endoftext|>") == 70_000
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    with pytest.raises(ValueError, match="70000.*uint16"):
        write(tmp_path / "tokenizer.json", tmp_path / "out" / "s")
    assert not list(tmp_path.glob("out/*"))


def test_atomic_write_leaves_no_files_on_error(tiny_tokenizer, tmp_path):
    def failing():
        for number in range(2500):  # more than one batch has been written when it fails
            yield f"d{number}", "the quick brown fox"
        raise RuntimeError("the source broke")

    with pytest.raises(RuntimeError, match="the source broke"):
        write(tiny_tokenizer, tmp_path / "s", failing())
    assert not list(tmp_path.iterdir())

    info = write(tiny_tokenizer, tmp_path / "s")  # an older shard of the same stem stays whole
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(RuntimeError):
        write(tiny_tokenizer, tmp_path / "s", failing())
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert discover_shards(tmp_path, "train", info.tokenizer_sha256) == [info]


def test_empty_docs_skipped(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s", [("a", ""), ("b", "fox"), ("c", " \n"), ("d", "dog")])
    assert info.doc_count == 2
    assert pq.read_table(tmp_path / "s.docs.parquet")["doc_id"].to_pylist() == ["b", "d"]
    assert manifest_of(info)["skipped_empty"] == 2


def test_a_shard_without_documents_is_refused(tiny_tokenizer, tmp_path):
    with pytest.raises(ValueError, match="no documents"):
        write(tiny_tokenizer, tmp_path / "s", [("a", ""), ("b", "\t")])
    assert not list(tmp_path.iterdir())


def test_max_tokens_takes_whole_documents_and_never_passes_it(tiny_tokenizer, tmp_path):
    length = len(encode(tiny_tokenizer, "the quick brown fox")) + 1
    taken = []

    def docs():
        for number in range(5000):
            taken.append(number)
            yield f"d{number}", "the quick brown fox"

    info = write(tiny_tokenizer, tmp_path / "s", docs(), max_tokens=3 * length + length // 2)
    assert (info.doc_count, info.token_count) == (3, 3 * length)
    assert len(taken) < 5000  # the source is not read to its end
    exact = write(tiny_tokenizer, tmp_path / "e", docs(), max_tokens=3 * length)
    assert exact.token_count == 3 * length


def test_discover_refuses_other_tokenizer(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s")
    with pytest.raises(ValueError, match="tokenizer"):
        discover_shards(tmp_path, "train", "0" * 64)
    other = Tokenizer.from_file(str(tiny_tokenizer))
    other.add_special_tokens(["<|extra|>"])
    other.save(str(tmp_path / "other.json"))  # a JSON file in the folder that is not a manifest
    write(tmp_path / "other.json", tmp_path / "t")
    with pytest.raises(ValueError, match="tokenizer"):
        discover_shards(tmp_path, "train", info.tokenizer_sha256)


def test_discover_sorts_and_keeps_to_one_split(tiny_tokenizer, tmp_path):
    b = write(tiny_tokenizer, tmp_path / "train" / "b")
    a = write(tiny_tokenizer, tmp_path / "z" / "a", pack_id="a")
    held = write(tiny_tokenizer, tmp_path / "eval" / "indic.hi", split="eval", slice_name="indic.hi")
    shutil.copy(tiny_tokenizer, tmp_path / "tokenizer.json")
    (tmp_path / "pools.json").write_text("[]\n", encoding="utf-8")
    assert discover_shards(tmp_path, "train", a.tokenizer_sha256) == [a, b]
    assert discover_shards(tmp_path, "eval", a.tokenizer_sha256) == [held]
    assert held.slice == "indic.hi"


def test_discover_refuses_duplicate_stems(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "one" / "s")
    write(tiny_tokenizer, tmp_path / "two" / "s")
    with pytest.raises(ValueError, match="duplicate"):
        discover_shards(tmp_path, "train", info.tokenizer_sha256)


@pytest.mark.parametrize("suffix", [".bin", ".idx.npy", ".docs.parquet"])
def test_discover_refuses_a_missing_file(tiny_tokenizer, tmp_path, suffix):
    info = write(tiny_tokenizer, tmp_path / "s")
    (tmp_path / f"s{suffix}").unlink()
    with pytest.raises(FileNotFoundError, match="s" + suffix.replace(".", r"\.")):
        discover_shards(tmp_path, "train", info.tokenizer_sha256)


def test_discover_refuses_a_missing_folder_and_an_unknown_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_shards(tmp_path / "nowhere", "train", "0" * 64)
    with pytest.raises(ValueError, match="split"):
        discover_shards(tmp_path, "dev", "0" * 64)


def test_open_shard_refuses_a_cut_off_file(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s")
    data = (tmp_path / "s.bin").read_bytes()
    (tmp_path / "s.bin").write_bytes(data[:-2])
    with pytest.raises(ValueError, match="does not match its manifest"):
        open_shard(info)


def test_shard_set_sha256(tiny_tokenizer, tmp_path):
    a = write(tiny_tokenizer, tmp_path / "x" / "a")
    b = write(tiny_tokenizer, tmp_path / "y" / "a.b")
    lines = sorted([f"a {a.manifest_sha256}\n", f"a.b {b.manifest_sha256}\n"])
    expected = hashlib.sha256("".join(lines).encode()).hexdigest()
    assert shard_set_sha256([a, b]) == shard_set_sha256([b, a]) == expected


def build_at(monkeypatch, moment, tokenizer, stem, docs=DOCS, **kwargs):
    class Clock:
        @staticmethod
        def now(tz):
            return datetime.fromisoformat(moment).astimezone(tz)

    monkeypatch.setattr(shards, "datetime", Clock)
    return write(tokenizer, stem, docs, **kwargs)


def test_rebuilding_the_same_documents_gives_the_same_shard_set(tiny_tokenizer, tmp_path, monkeypatch):
    first = build_at(monkeypatch, "2026-01-01T00:00:00+00:00", tiny_tokenizer, tmp_path / "one" / "s")
    second = build_at(monkeypatch, "2026-02-02T00:00:00+00:00", tiny_tokenizer, tmp_path / "two" / "s",
                      [*DOCS, ("empty", " ")], sources=[{"revision": "c" * 40}])
    assert manifest_of(first)["created_utc"] != manifest_of(second)["created_utc"]
    assert manifest_of(second)["skipped_empty"] == 1
    assert shard_set_sha256([first]) == shard_set_sha256([second])


@pytest.mark.parametrize("change", ["doc_id", "lang"])
def test_a_changed_document_row_changes_the_shard_set(tiny_tokenizer, tmp_path, change):
    first = write(tiny_tokenizer, tmp_path / "one" / "s")
    if change == "doc_id":
        second = write(tiny_tokenizer, tmp_path / "two" / "s", [("other", DOCS[0][1]), *DOCS[1:]])
    else:
        second = write(tiny_tokenizer, tmp_path / "two" / "s", lang="mr")
    assert manifest_of(first)["bin_sha256"] == manifest_of(second)["bin_sha256"]
    assert shard_set_sha256([first]) != shard_set_sha256([second])


def test_verify_shard_passes_a_whole_shard(tiny_tokenizer, tmp_path):
    assert verify_shard(write(tiny_tokenizer, tmp_path / "s")) is None


def test_verify_shard_refuses_changed_tokens(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s")
    data = bytearray((tmp_path / "s.bin").read_bytes())
    data[0] ^= 1  # the same size, so only the hash sees it
    (tmp_path / "s.bin").write_bytes(data)
    with pytest.raises(ValueError, match="bin_sha256"):
        verify_shard(info)


@pytest.mark.parametrize("edit", [
    lambda table: table.slice(0, 2),
    lambda table: table.set_column(0, "doc_id", pa.array(["d0", "x", "d2"])),
])
def test_verify_shard_refuses_changed_document_rows(tiny_tokenizer, tmp_path, edit):
    info = write(tiny_tokenizer, tmp_path / "s")
    pq.write_table(edit(pq.read_table(tmp_path / "s.docs.parquet")), tmp_path / "s.docs.parquet")
    with pytest.raises(ValueError, match="docs"):
        verify_shard(info)


def test_verify_shard_refuses_moved_offsets(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s")
    offsets = np.load(tmp_path / "s.idx.npy")
    offsets[1] -= 1  # the ends and the count still agree with the manifest
    np.save(tmp_path / "s.idx.npy", offsets)
    with pytest.raises(ValueError, match="offsets"):
        verify_shard(info)


def test_verify_shard_refuses_another_build_at_the_same_stem(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "s")
    write(tiny_tokenizer, tmp_path / "s", DOCS[:2])
    with pytest.raises(ValueError, match="manifest"):
        verify_shard(info)


def test_discover_refuses_tokens_without_a_manifest(tiny_tokenizer, tmp_path):
    info = write(tiny_tokenizer, tmp_path / "train" / "a")
    write(tiny_tokenizer, tmp_path / "train" / "b")
    (tmp_path / "train" / "b.json").unlink()  # as a rebuild stopped between its renames leaves it
    with pytest.raises(FileNotFoundError, match=r"b\.bin.*interrupted"):
        discover_shards(tmp_path, "train", info.tokenizer_sha256)
