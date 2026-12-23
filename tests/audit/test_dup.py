import unicodedata

from bda.audit.dup import NearDupIndex, exact_dup_rate, near_dup_flags, near_dup_rate


def words(start, stop):
    return " ".join(f"w{i}" for i in range(start, stop))


def pair(shared, extra):
    """Two documents whose word 5-gram Jaccard is shared / (shared + 2 * extra)."""
    base = shared + 4  # a run of n words has n - 4 shingles
    return [words(0, base + extra), words(0, base) + " " + " ".join(f"v{i}" for i in range(extra))]


def test_exact_dup_rate_uses_nfc_and_collapsed_whitespace():
    nfd = unicodedata.normalize("NFD", "ড়  café")
    assert exact_dup_rate([unicodedata.normalize("NFC", "ড় café"), nfd, "other"]) == 1 / 3


def test_near_dup_flags_jaccard_09_but_not_05():
    close = pair(180, 10)  # 180 / 200 = 0.9
    far = pair(100, 50)  # 100 / 200 = 0.5
    assert near_dup_rate(close) == 0.5
    assert near_dup_rate(far) == 0.0


def test_near_dup_counts_exact_duplicates_and_keeps_the_first():
    assert near_dup_flags(["a b c", "a b c", "d e f"]) == [False, True, False]


def test_near_dup_verifies_candidates_by_true_jaccard():
    assert near_dup_rate(pair(150, 25), threshold=0.8) == 0.0  # 0.75: often an LSH candidate, never a duplicate


def test_empty_input():
    assert exact_dup_rate([]) == 0.0
    assert near_dup_rate([]) == 0.0


def test_near_dup_index_names_the_kept_document_a_duplicate_repeats():
    index = NearDupIndex()
    first = " ".join(f"a{i}" for i in range(60))
    second = " ".join(f"b{i}" for i in range(60))
    assert index.add(first) is None and index.add(second) is None
    assert index.add(second.replace("b59", "z")) == 1  # one word changed
    assert index.add(first) == 0
    assert index.add(" ".join(f"c{i}" for i in range(60))) is None
    assert index.add(second.replace("b59", "z")) == 1  # an exact copy of a dropped one goes where that one went
