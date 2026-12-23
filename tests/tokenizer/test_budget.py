import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
import regex
from tokenizers import Tokenizer

from bda.tokenizer.budget import (
    BUCKETS,
    combine,
    interference,
    piece_bucket,
    split_corpus,
    split_pieces,
    train_buckets,
)
from bda.tokenizer.corpus import MANIFEST, NEWLINE, read_corpus
from bda.tokenizer.train_bpe import SPECIALS, train_raw
from bda.tokenizer.truncate import truncate

DEPTH = 600
# "common" and "other" run out of merges before their share, so the natural exhaustion path is always taken
BUDGETS = {bucket: 250 for bucket in BUCKETS} | {"common": 400, "other": 10}

LINES = [
    "আমি বাংলায় গান গাই, ১৯৭১ সালের ৳৫০।",
    "\u09dc\u09bc " + unicodedata.normalize("NFD", "কোথায় যাচ্ছ বড়ো"),  # NFD input with nukta
    "def f(x):\n    return {'a': x[0] >= 3.14}\t# ok\r\n",
    "🇮🇳 👩\u200d💻 1️⃣ 😀😀",
]


@pytest.fixture(scope="module")
def bucket_dir(corpus_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("buckets")
    return out, split_corpus(corpus_dir, out, workers=2)


@pytest.fixture(scope="module")
def depths():
    return dict.fromkeys(BUCKETS, DEPTH)


@pytest.fixture(scope="module")
def buckets(bucket_dir, depths, tmp_path_factory):
    return train_buckets(bucket_dir[0], depths, tmp_path_factory.mktemp("bucket_tokenizers"))


@pytest.fixture(scope="module")
def combined(buckets, depths, tmp_path_factory):
    """``combined(vocab_size, budgets)``: the path of that combined tokenizer, built once."""
    done = {}

    def get(vocab_size: int, budgets: dict[str, int] = BUDGETS) -> Path:
        key = (vocab_size, tuple(sorted(budgets.items())))
        if key not in done:
            out = tmp_path_factory.mktemp("combined") / "tokenizer.json"
            done[key] = combine(buckets, budgets, vocab_size, out, depths=depths)
        return done[key]

    return get


def load(path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def model(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["model"]


def report(path) -> dict:
    return json.loads((Path(path).parent / "budget_report.json").read_text(encoding="utf-8"))


def pieces_of(lines, bucket: str) -> list[str]:
    return [piece for line in lines for piece in split_pieces(line) if piece_bucket(piece) == bucket]


@pytest.mark.parametrize(("piece", "bucket"), [
    (" भारत", "Devanagari"), ("।", "common"), (" AI", "Latin"), ("ਪੰਜਾਬ", "Gurmukhi"), ("پاکستان", "Arabic"),
    ("😀", "common"), ("ᱚᱞ", "other"), ("7", "common"), ("\u0378", "common"),
])
def test_piece_bucket(piece, bucket):
    assert piece_bucket(piece) == bucket


def test_split_pieces_normalises_to_nfc():
    assert split_pieces(unicodedata.normalize("NFD", "é बड़ो")) == split_pieces(unicodedata.normalize("NFC", "é बड़ो"))


def test_pieces_are_fixed_points(held_out):
    for line in held_out + LINES:
        for piece in split_pieces(line):
            assert split_pieces(piece) == [piece]


def test_split_corpus_keeps_every_piece(corpus_dir, bucket_dir):
    out, counts = bucket_dir
    expected = Counter(piece for document in read_corpus(corpus_dir) for piece in split_pieces(document))
    assert tuple(counts) == BUCKETS
    found = Counter()
    for bucket in BUCKETS:
        pieces = list(read_corpus(out / bucket))  # every bucket has a corpus of its own, even an empty one
        assert len(pieces) == counts[bucket]
        assert {piece_bucket(piece) for piece in pieces} <= {bucket}
        found.update(pieces)
    assert found == expected
    assert counts["other"] == 0 and counts["Latin"] > 0 and counts["common"] > 0
    assert any("\n" in piece for piece in found)  # newlines survive the one-piece-per-line files
    assert NEWLINE not in "".join(found)
    assert not list(out.rglob("*.tmp"))
    assert json.loads((out / "Latin" / MANIFEST).read_text(encoding="utf-8"))["parts"] == {
        "Latin": {"pieces": counts["Latin"]}}


def test_split_corpus_is_the_same_with_one_worker(corpus_dir, bucket_dir, tmp_path):
    out, counts = bucket_dir
    assert split_corpus(corpus_dir, tmp_path, workers=1) == counts
    for bucket in BUCKETS:
        assert (tmp_path / bucket / f"{bucket}.txt").read_bytes() == (out / bucket / f"{bucket}.txt").read_bytes()


def test_train_buckets(buckets):
    assert tuple(buckets) == BUCKETS
    sizes = {bucket: len(model(path)["vocab"]) - 256 for bucket, path in buckets.items()}
    assert sizes["Latin"] == DEPTH and sizes["other"] == 0 and 0 < sizes["common"] < DEPTH
    assert load(buckets["Latin"]).get_added_tokens_decoder() == {}


def test_combine_exact_size_and_specials_last(combined):
    tokenizer = load(combined(3000))
    assert tokenizer.get_vocab_size(with_added_tokens=True) == 3000
    assert sorted(tokenizer.get_vocab().values()) == list(range(3000))
    assert [tokenizer.token_to_id(s) for s in SPECIALS] == list(range(3000 - 256, 3000))
    assert sum(row["taken"] for row in report(combined(3000))["buckets"].values()) == 3000 - 512


def test_combine_reports_natural_exhaustion(combined, buckets):
    rows = report(combined(3000))["buckets"]
    for bucket in ("common", "other"):
        assert rows[bucket]["exhausted_naturally"] and not rows[bucket]["too_shallow"]
        assert rows[bucket]["trained"] == len(model(buckets[bucket])["vocab"]) - 256 < rows[bucket]["depth"]
    assert not rows["Latin"]["exhausted_naturally"] and not rows["Latin"]["too_shallow"]


def test_combine_truncation_equals_smaller_combine(combined, held_out, tmp_path):
    cut = truncate(combined(3000), 1500, tmp_path / "tokenizer.json")
    direct = combined(1500)
    assert model(cut)["merges"] == model(direct)["merges"]
    a, b = load(cut), load(direct)
    assert a.get_vocab() == b.get_vocab()
    assert len(held_out) == 200
    for line in held_out:
        assert a.encode(line).ids == b.encode(line).ids


def test_cut_equals_combining_smaller_depths(combined, bucket_dir, tmp_path):
    """Buckets trained only as deep as the smaller combine reads them give the cut of the larger one."""
    rows = report(combined(1500))["buckets"]
    # a bucket that ran out of pairs needs one more than it used, to run out the same way and not read as too shallow
    depths = {bucket: row["depth_used"] + row["exhausted_naturally"] for bucket, row in rows.items()}
    assert all(depth < DEPTH for depth in depths.values())
    shallow = train_buckets(bucket_dir[0], depths, tmp_path / "buckets")
    direct = combine(shallow, BUDGETS, 1500, tmp_path / "direct" / "tokenizer.json", depths=depths)
    cut = truncate(combined(3000), 1500, tmp_path / "cut.json")
    assert model(direct)["merges"] == model(cut)["merges"]
    assert load(direct).get_vocab() == load(cut).get_vocab()


def test_combine_roundtrip(combined):
    tokenizer = load(combined(3000))
    for line in LINES:
        assert tokenizer.decode(tokenizer.encode(line).ids) == unicodedata.normalize("NFC", line)


_SCRIPTS = ("Latin", "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada",
            "Malayalam", "Arabic", "Greek", "Han", "Ol_Chiki")
_NEUTRAL = regex.compile(r"[\p{Script=Common}\p{Script=Inherited}\p{Script=Unknown}\uFFFD]")
_SCRIPT = {name: regex.compile(rf"\p{{Script={name}}}") for name in _SCRIPTS}


def scripts_in(text: str) -> set[str]:
    found = set()
    for char in text:
        if not _NEUTRAL.match(char):
            names = [name for name, pattern in _SCRIPT.items() if pattern.match(char)]
            assert names, f"U+{ord(char):04X} is of a script the test does not know"
            found.update(names)
    return found


def test_combine_no_cross_script_tokens(combined, held_out):
    path = combined(3000)
    tokenizer = load(path)
    crossed = {text for text in (tokenizer.decoder.decode([t]) for t in model(path)["vocab"]) if len(scripts_in(text)) > 1}
    assert not crossed
    for line in held_out:
        line = unicodedata.normalize("NFC", line)
        for start, end in tokenizer.encode(line).offsets:
            assert len(scripts_in(line[start:end])) <= 1, line[start:end]


def test_doubling_a_budget_shifts_allocation(combined, held_out):
    before, after = combined(3000), combined(3000, BUDGETS | {"Bengali": 2 * BUDGETS["Bengali"]})
    assert report(after)["buckets"]["Bengali"]["taken"] > report(before)["buckets"]["Bengali"]["taken"]
    pieces = pieces_of(held_out, "Bengali")
    assert pieces

    def tokens(path):
        tokenizer = load(path)
        return sum(len(tokenizer.encode(piece).ids) for piece in pieces)

    assert tokens(after) < tokens(before)


def test_combine_raises_on_shallow_bucket(bucket_dir, buckets, depths, tmp_path):
    shallow = depths | {"Bengali": 20}
    paths = buckets | train_buckets(bucket_dir[0], {"Bengali": 20}, tmp_path / "shallow")
    out = tmp_path / "combined" / "tokenizer.json"
    with pytest.raises(ValueError, match="Bengali"):
        combine(paths, BUDGETS, 3000, out, depths=shallow)
    assert not out.exists()
    assert report(out)["buckets"]["Bengali"]["too_shallow"]
    assert not report(out)["buckets"]["Bengali"]["exhausted_naturally"]
    assert not report(out)["written"]


# Buckets written by hand, to fix the combine order, the duplicates and the errors exactly.


def handmade(path: Path, *merges: tuple[str, str]) -> Path:
    data = json.loads(train_raw([], 256, 2).to_str())
    for pair in merges:
        data["model"]["vocab"].setdefault("".join(pair), len(data["model"]["vocab"]))
        data["model"]["merges"].append(list(pair))
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def merged(tmp_path, lists: dict, budgets: dict, size: int, depths: dict | None = None):
    paths = {bucket: handmade(tmp_path / f"{bucket}.json", *merges) for bucket, merges in lists.items()}
    depths = depths or {bucket: 100 for bucket in lists}
    out = combine(paths, budgets, 256 + size + 1, tmp_path / "out" / "tokenizer.json", depths=depths,
                  specials=["<s>"])
    return [tuple(pair) for pair in model(out)["merges"]], report(out)["buckets"], paths, out


def test_combine_order_is_by_share_of_budget_then_bucket(tmp_path):
    lists = {"Bengali": [("g", "h"), ("i", "j"), ("k", "l")], "Latin": [("a", "b"), ("c", "d"), ("e", "f")]}
    merges, _, _, _ = merged(tmp_path, lists, {"Latin": 2, "Bengali": 1}, 5)
    # Latin's keys are 0.5, 1.0, 1.5 and Bengali's 1.0, 2.0; at 1.0 Latin comes first in BUCKETS
    assert merges == [("a", "b"), ("c", "d"), ("g", "h"), ("e", "f"), ("i", "j")]


def test_combine_skips_a_token_that_exists(tmp_path):
    lists = {"Latin": [("a", "b"), ("b", "c"), ("ab", "c")],
             "Bengali": [("a", "b"), ("b", "c"), ("a", "bc"), ("x", "y")]}
    merges, rows, _, _ = merged(tmp_path, lists, {"Latin": 1, "Bengali": 1}, 4)
    # Latin takes "ab"; Bengali skips it and takes "bc"; Latin skips that and takes "abc"; Bengali skips it, takes "xy"
    assert merges == [("a", "b"), ("b", "c"), ("ab", "c"), ("x", "y")]
    assert rows["Latin"]["taken"] == rows["Bengali"]["taken"] == 2
    assert rows["Latin"]["duplicates_skipped"] == 1 and rows["Latin"]["rules_lost"] == 0
    assert rows["Bengali"]["duplicates_skipped"] == 2
    assert rows["Bengali"]["rules_lost"] == 1  # ("a", "bc") spells "abc" another way than Latin's pair
    assert rows["Bengali"]["depth_used"] == 4


def test_combine_gives_a_zero_budget_nothing(tmp_path):
    lists = {"Latin": [("a", "b")], "Bengali": [("c", "d")]}
    merges, rows, _, _ = merged(tmp_path, lists, {"Latin": 1, "Bengali": 0}, 1)
    assert merges == [("a", "b")]
    assert rows["Bengali"]["taken"] == 0


def test_combine_warns_when_every_bucket_is_spent(tmp_path):
    path = handmade(tmp_path / "Latin.json", ("a", "b"))
    with pytest.warns(UserWarning, match="258 tokens, not 300"):
        out = combine({"Latin": path}, {"Latin": 1}, 300, tmp_path / "tokenizer.json", depths={"Latin": 5},
                      specials=["<s>"])
    assert load(out).get_vocab_size() == 258


@pytest.mark.parametrize(("budgets", "size", "match"), [
    ({"Latin": 1}, 200, "at least 257"),
    ({"Latin": -1}, 300, "negative"),
    ({"Klingon": 1}, 300, "Klingon"),
    ({"Latin": 0}, 300, "no bucket has a budget"),
    ({"Bengali": 1}, 300, "Bengali"),  # a budget with no tokenizer
])
def test_combine_refuses_bad_input(tmp_path, budgets, size, match):
    path = handmade(tmp_path / "Latin.json", ("a", "b"))
    with pytest.raises(ValueError, match=match):
        combine({"Latin": path}, budgets, size, tmp_path / "tokenizer.json", depths={"Latin": 5}, specials=["<s>"])
    assert not (tmp_path / "tokenizer.json").exists()


def test_interference_counts_pieces_read_differently(tmp_path):
    lists = {"Latin": [("b", "c")], "Bengali": [("a", "b")]}
    _, _, paths, out = merged(tmp_path, lists, {"Latin": 1, "Bengali": 1}, 2)
    # alone, Bengali reads "abc" as "ab" "c"; together, ("b", "c") comes first
    assert interference(out, paths["Bengali"], Counter({"abc": 3, "x": 1})) == 0.75
    assert interference(out, paths["Bengali"], ["abc", "x", "abc", "abc"]) == 0.75
    assert interference(out, paths["Bengali"], iter(["x"])) == 0.0
    with pytest.raises(ValueError, match="no pieces"):
        interference(out, paths["Bengali"], [])


def test_interference_compares_bytes_not_ids(combined, buckets, held_out):
    path, latin = combined(3000), pieces_of(held_out, "Latin")
    ascii_only = [piece for piece in latin if piece.isascii()]
    together, alone = load(path), load(buckets["Latin"])
    assert any(together.encode(p).ids != alone.encode(p).ids for p in ascii_only)
    assert interference(path, buckets["Latin"], ascii_only) == 0.0
    # a joiner inside a Latin word is bytes the other buckets merge too
    assert 0 < interference(path, buckets["Latin"], latin) < 0.05
