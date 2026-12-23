"""E5: slices, retention, calibration and the frozen rules. Fixture text is written here, never from a dataset."""

import json
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bda.filters import e5
from bda.filters.e5 import (
    calibrate,
    calibrate_thresholds,
    decide,
    draw_slices,
    edu_rows,
    failed_rules,
    half_of,
    heuristic_rows,
    india_host,
    load_slices,
    material_bias,
    pair_id,
    recipe_acceptable,
    retention_table,
    route,
    stop_word_lists,
    summary_line,
)


@pytest.mark.parametrize(
    "url", ["https://www.example.co.in/x", "http://abc.nic.in", "https://site.in", "https://A.IN./"]
)
def test_india_host(url):
    assert india_host(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://india.com",
        "https://linkedin.com/in/x",
        "https://in.gov.example.org",
        "https://example.bin",
        "not a url",
        "/in",
        "",
        None,
        "http://[broken",
    ],
)
def test_not_india_host(url):
    assert not india_host(url)


def test_calibrate_matches_english_retention():
    scores = {"hi": np.linspace(0, 4, 1001, dtype=np.float32)}
    assert calibrate_thresholds(0.5, scores)["hi"] == pytest.approx(2.0, abs=0.05)


def test_calibrate_ties_pick_the_higher_threshold():
    # retention is 0.75 at 2 and 0.5 at 3: both are 0.125 from 0.625
    assert calibrate_thresholds(0.625, {"hi": np.array([4.0, 2.0, 1.0, 3.0])}) == {"hi": 3.0}


def test_calibrate_searches_each_language_on_its_own_scores():
    scores = {"hi": np.array([0.0, 1.0, 2.0, 3.0]), "ta": np.array([10.0, 11.0, 12.0, 13.0])}
    assert calibrate_thresholds(0.25, scores) == {"hi": 3.0, "ta": 13.0}
    with pytest.raises(ValueError, match="bn"):
        calibrate_thresholds(0.5, {"bn": np.array([])})


def test_material_bias_boundary():
    assert material_bias(0.45, 0.60)  # exactly 15 points (0.6 - 0.45 is 0.1499999... in floats)
    assert material_bias(0.65, 0.80)
    assert not material_bias(0.6501, 0.80)  # 14.99 points
    assert not material_bias(0.90, 0.60)  # above global English is not bias


def test_recipe_acceptable_boundary():
    for ret, en in ((0.70, 0.75), (0.75, 0.70)):  # 5 points, either way
        assert recipe_acceptable(ret, en)
    assert not recipe_acceptable(0.6999, 0.75)  # 5.01 points
    assert not recipe_acceptable(0.75, 0.6999)


def test_pair_halves_deterministic():
    ids = [pair_id(f"Press release number {i}.") for i in range(1000)]
    assert ids == [pair_id(f"Press release number {i}.") for i in range(1000)]
    assert all(len(i) == 16 for i in ids)
    halves = [half_of(i) for i in ids]
    assert set(halves) == {"A", "B"} and 400 <= halves.count("A") <= 600
    assert pair_id("e\u0301") == pair_id("\u00e9")  # NFC


def test_route_by_dominant_script():
    assert route("The river rose again.", "hi") == "en"  # an English document inside an Indic slice
    assert route("नदी फिर भर गई।", "hi") == "hi"
    assert route("नदी फिर भर गई।", "mr") == "mr"  # the script cannot tell them apart; the slice's label does
    assert route("yaar kya match tha", "hi-Latn") == "en"  # romanized routing waits for E20
    assert route("1234 5678", "ta") == "ta"


# ------------------------------------------------------------------------------------------------------ draw_slices

HINDI = "गाँव के किसान सुबह जल्दी उठकर खेत जाते हैं और शाम को लौटते हैं।"
ASSAMESE = "আমাৰ গাঁৱৰ কাষেৰে এখন সৰু নদী বৈ যায়।"
ENGLISH_LINE = "The farmers of the village leave for the fields before the sun is up."


def _parquet(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return path


@pytest.fixture
def cfg(tmp_path):
    root = tmp_path / "hub"
    english = [f"{i}. {ENGLISH_LINE}" for i in range(30)]
    hindi = [f"{i} {HINDI}" for i in range(30)]
    src = [*english, english[0], f"{ENGLISH_LINE} again", "Untranslated release.", "सिर्फ़ हिन्दी।"]
    tgt = [*hindi, hindi[0], "Still in English.", "Untranslated release.", "हिन्दी ही।"]
    _parquet(root / "pralekha/train/eng_hin-0.parquet", src_txt=src, tgt_txt=tgt)
    web = [f"{i} {HINDI} वेब" for i in range(20)]
    _parquet(root / "fineweb2/data/hin_Deva/test/0.parquet", text=[*web, web[0], "  "])
    _parquet(root / "fineweb2/data/asm_Beng/test/0.parquet", text=[f"{i} {ASSAMESE}" for i in range(9)])
    urls = [f"https://site{i}.co.in/a" if i % 3 == 0 else f"https://site{i}.com/a" for i in range(90)]
    texts = [f"Page {i}. {ENGLISH_LINE}" for i in range(90)]
    _parquet(root / "fineweb/sample/10BT/0.parquet", text=texts, url=urls)
    lok = [f"Question {i}: {ENGLISH_LINE}" for i in range(20)] + [HINDI]
    _parquet(tmp_path / "e1/lok.parquet", doc_id=[f"l{i}" for i in range(21)], text=lok)
    _parquet(
        tmp_path / "e1/hinglish.parquet", doc_id=[f"h{i}" for i in range(20)], text=[f"yaar {i}" for i in range(20)]
    )
    _parquet(
        tmp_path / "e1/as.parquet", doc_id=[f"a{i}" for i in range(12)], text=[f"{i} {ASSAMESE} ক" for i in range(12)]
    )
    return {
        "seed": 1234,
        "pralekha": {
            "hf_id": "ai4bharat/Pralekha", "revision": "0" * 40, "root": str(root / "pralekha"),
            "files": "train/{split}-*.parquet", "pairs_per_language": 10, "buffer": 8, "splits": {"hi": "eng_hin"},
        },
        "indic_web": {
            "hf_id": "HuggingFaceFW/fineweb-2", "revision": "1" * 40, "root": str(root / "fineweb2"),
            "files": "data/{split}/test/*.parquet", "docs_per_language": 6, "stopword_docs_per_language": 8,
            "buffer": 4, "splits": {"hi": "hin_Deva", "as": "asm_Beng"},
            "stopword_files": {"as": str(tmp_path / "e1/as.parquet")},
        },
        "english": {
            "hf_id": "HuggingFaceFW/fineweb", "revision": "2" * 40, "root": str(root / "fineweb"),
            "files": "sample/10BT/*.parquet", "docs_per_slice": 12, "e5_docs": 9, "buffer": 16, "max_rows": 1000,
            "max_bytes": 10**9,
        },
        "en_parliament": {"sample": str(tmp_path / "e1/lok.parquet"), "docs": 15, "min_latin": 0.9},
        "hinglish": {"sample": str(tmp_path / "e1/hinglish.parquet"), "docs": 15},
    }  # fmt: skip


def _read(path):
    return pq.read_table(path).to_pandas()


def test_draw_slices_writes_one_parquet_per_slice(cfg, tmp_path):
    out = tmp_path / "out"
    paths = draw_slices(cfg, out)
    assert set(paths) == {
        "pralekha.hi", "pralekha.en.hi", "indic_web.hi", "indic_web.as", "stopwords.hi", "stopwords.as", "en_global",
        "en_indian", "en_global_spare", "en_indian_spare", "en_parliament", "hinglish",
    }  # fmt: skip
    for name, path in paths.items():
        frame = _read(path)
        assert list(frame.columns) == ["doc_id", "text", "slice", "lang", "register", "pair_id", "half"], name
        assert set(frame["slice"]) == {name} and frame["doc_id"].is_unique
        manifest = json.loads((out / "manifests" / f"{name}.json").read_text())
        assert manifest["rows"] == len(frame) and len(manifest["sha256"]) == 64
        assert str(tmp_path) not in json.dumps(manifest)  # no private paths in what gets committed
    assert not list(out.rglob("*.tmp"))


def test_pralekha_pairs_are_matched_translations(cfg, tmp_path):
    paths = draw_slices(cfg, tmp_path / "out")
    hi, en = _read(paths["pralekha.hi"]), _read(paths["pralekha.en.hi"])
    assert len(hi) == len(en) == 10
    assert list(hi["pair_id"]) == list(en["pair_id"]) and hi["pair_id"].is_unique
    assert list(hi["half"]) == list(en["half"]) == [half_of(i) for i in en["pair_id"]]
    assert list(en["pair_id"]) == [pair_id(text) for text in en["text"]]
    assert set(hi["lang"]) == {"hi"} and set(en["lang"]) == {"en"} and set(en["register"]) == {"government"}
    # an untranslated row, or one whose sides are in the wrong script, is not a matched pair
    assert not set(en["text"]) & {"Untranslated release.", "सिर्फ़ हिन्दी।", f"{ENGLISH_LINE} again"}


def test_slices_are_disjoint_and_spares_are_recorded(cfg, tmp_path):
    out = tmp_path / "out"
    paths = draw_slices(cfg, out)
    frames = {name: _read(path) for name, path in paths.items()}
    for lang in ("hi", "as"):
        assert len(frames[f"indic_web.{lang}"]) == 6
        assert not set(frames[f"indic_web.{lang}"]["text"]) & set(frames[f"stopwords.{lang}"]["text"])
    assert len(frames["stopwords.hi"]) == 8
    assert all(text.endswith(" ক") for text in frames["stopwords.as"]["text"])  # from the fallback file
    assert len(frames["en_global"]) == len(frames["en_indian"]) == 9
    assert len(frames["en_global_spare"]) == len(frames["en_indian_spare"]) == 3
    spare = json.loads((out / "manifests" / "spare_ids.json").read_text())
    for name in ("en_global", "en_indian"):
        assert spare[name] == list(frames[f"{name}_spare"]["doc_id"])
        assert not set(spare[name]) & set(frames[name]["doc_id"])
    scanned = json.loads((out / "manifests" / "en_indian.json").read_text())
    assert 0 < scanned["rows_scanned"] <= 90 and scanned["bytes_read"] > 0
    assert len(frames["en_parliament"]) == 15 and HINDI not in set(frames["en_parliament"]["text"])
    assert len(frames["hinglish"]) == 15 and set(frames["hinglish"]["lang"]) == {"hi-Latn"}


def test_draw_slices_is_deterministic(cfg, tmp_path):
    first, second = draw_slices(cfg, tmp_path / "a"), draw_slices(cfg, tmp_path / "b")
    for name in first:
        pd.testing.assert_frame_equal(_read(first[name]), _read(second[name]))


def test_slices_are_nfc_and_keep_their_case(cfg, tmp_path):
    """datatrove matches stop words case-sensitively, so a lower-cased slice would not be the document it filters."""
    raw = "Cafe\u0301 owners in New Delhi RETURN at 5 PM."  # NFD e-acute, capitals
    _parquet(tmp_path / "e1/hinglish.parquet", doc_id=["h0"], text=[raw])
    paths = draw_slices(cfg, tmp_path / "out")
    assert list(_read(paths["hinglish"])["text"]) == ["Caf\u00e9 owners in New Delhi RETURN at 5 PM."]
    for name in ("en_global", "en_indian"):
        assert all(text.startswith("Page ") for text in _read(paths[name])["text"])
    assert all(ENGLISH_LINE in text for text in _read(paths["pralekha.en.hi"])["text"])


def test_english_scan_stops_at_the_row_cap(cfg, tmp_path):
    cfg["english"] |= {"max_rows": 30, "buffer": 4}
    paths = draw_slices(cfg, tmp_path / "out")
    manifest = json.loads((tmp_path / "out/manifests/en_indian.json").read_text())
    assert manifest["rows_scanned"] == 30 and manifest["short_by"] == 2  # 10 of the 30 rows are Indian hosts
    assert len(_read(paths["en_indian"])) == 9 and len(_read(paths["en_indian_spare"])) == 1


# ------------------------------------------------------------------------------------------------- scores and rules

INDIC_DOC = "\n".join(
    f"{sentence} है।"
    for sentence in (
        "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं और लोग",
        "गाँव के किसान सुबह जल्दी उठकर खेत की ओर जाते रहते",
        "बच्चे स्कूल से लौटकर दोस्तों के साथ मैदान में खेलते दिखते",
        "बारिश के मौसम में नदियाँ पानी से भर कर बहने लगती",
        "त्योहार की रात घरों को दीयों से सजाकर रोशन किया जाता",
        "पुस्तकालय में बैठकर पढ़ने से मनुष्य का ज्ञान बढ़ता रहता",
    )
)


def _docs(rows):
    columns = ["doc_id", "text", "slice", "lang", "register", "pair_id", "half"]
    return pd.DataFrame(rows, columns=columns)


def test_heuristic_rows_report_three_variants_and_both_c4_presets():
    pytest.importorskip("datatrove")
    docs = _docs([("d1", INDIC_DOC, "indic_web.hi", "hi", "web", None, None)])
    rows = heuristic_rows(docs, {"hi": ["के", "है", "में", "से"]})
    assert len(rows) == 4 * 3
    assert set(rows["filter"]) == {"gopher_quality", "gopher_repetition", "c4_default", "c4_fineweb"}
    assert set(rows["variant"]) == {"english-original", "english-ours", "script-aware"}
    kept = rows.set_index(["filter", "variant"])["kept"]
    assert not kept["c4_default", "english-original"] and not kept["c4_default", "english-ours"]
    assert kept["c4_default", "script-aware"] and kept["c4_fineweb", "english-original"]
    assert not kept["gopher_quality", "english-original"] and kept["gopher_quality", "script-aware"]
    chars = rows.set_index(["filter", "variant"])[["chars", "chars_kept"]]
    assert chars.loc[("c4_default", "english-original")].tolist() == [len(INDIC_DOC), 0]
    assert chars.loc[("c4_default", "script-aware")].tolist() == [len(INDIC_DOC), len(INDIC_DOC)]
    assert set(rows.loc[rows["filter"] == "c4_fineweb", "threshold"]) == {"fineweb"}


def test_stop_words_come_from_their_own_slice():
    docs = _docs(
        [
            ("s1", "के के के है है में", "stopwords.hi", "hi", "web", None, None),
            ("d1", "नदी नदी नदी नदी", "indic_web.hi", "hi", "web", None, None),
        ]
    )
    lists = stop_word_lists(docs[docs["slice"].str.startswith("stopwords.")])
    assert lists["hi"]["words"] == ["के", "है", "में"] and lists["hi"]["docs"] == 1
    assert "FineWeb-2" in lists["hi"]["source"] and "datatrove" in lists["en"]["source"]
    assert set(lists["en"]["words"]) == {"the", "be", "to", "of", "and", "that", "have", "with"}
    with pytest.raises(ValueError, match="stopwords"):
        stop_word_lists(docs)  # a scored slice must never be a source


def test_edu_rows_use_the_default_rule_and_the_calibrated_thresholds():
    docs = _docs(
        [
            ("d1", "abc", "indic_web.hi", "hi", "web", None, None),
            ("d2", "abcd", "indic_web.as", "as", "web", None, None),
            ("d3", "ab", "en_global", "en", "web", None, None),
        ]
    )
    rows = edu_rows(docs, np.array([1.5, 1.5, 2.5], dtype=np.float32), {"hi": 1.25})
    kept = rows.set_index(["doc_id", "variant"])
    assert not kept.loc[("d1", "english-original"), "kept"] and kept.loc[("d1", "script-aware"), "kept"]
    assert kept.loc[("d1", "script-aware"), "chars_kept"] == 3
    assert ("d2", "script-aware") not in kept.index  # no Pralekha pairs for Assamese, so no threshold
    assert not kept.loc[("d3", "script-aware"), "kept"]  # English keeps the default rule; 2.5 rounds to 2
    assert set(rows["filter"]) == {"edu"}
    assert kept.loc[("d3", "script-aware"), "threshold"] == "int_score>=3"


def _pralekha(n_pairs, en_passes):
    """``n_pairs`` half-A pairs, ``en_passes`` of whose English sides pass the default rule, plus two half-B pairs."""
    rows, scores = [], []
    for i in range(n_pairs + 2):
        half = "A" if i < n_pairs else "B"
        rows.append((f"h{i}", "x", "pralekha.hi", "hi", "government", f"p{i}", half))
        rows.append((f"e{i}", "x", "pralekha.en.hi", "en", "government", f"p{i}", half))
        indic = i / n_pairs if half == "A" else 9.0
        english = (3.0 if i < en_passes else 0.0) if half == "A" else 5.0
        scores += [indic, english]
    return _docs(rows), np.array(scores, dtype=np.float32)


def test_calibrate_uses_half_a_of_each_language():
    docs, scores = _pralekha(200, 20)
    ((lang, entry),) = calibrate(docs, scores).items()
    assert lang == "hi" and entry["status"] == "calibrated" and (entry["n"], entry["en_passes"]) == (200, 20)
    assert entry["en_retention_half_a"] == 0.1
    assert entry["threshold"] == float(np.float32(180 / 200))  # keeps 20 of the 200 half-A Indic scores


@pytest.mark.parametrize(("n", "k"), [(6, 1), (199, 100), (500, 19), (500, 0)])
def test_calibrate_refuses_too_few_pairs_or_english_passes(n, k):
    docs, scores = _pralekha(n, k)
    assert calibrate(docs, scores) == {"hi": {"status": "uncalibrated", "n": n, "en_passes": k, "threshold": None}}


def _scores(slice_name, lang, kept, chars_kept=None, variant="english-original"):
    return pd.DataFrame(
        {
            "doc_id": [f"{slice_name}{i}" for i in range(len(kept))],
            "slice": slice_name,
            "lang": lang,
            "register": "web",
            "half": None,
            "filter": "edu",
            "variant": variant,
            "threshold": "int_score>=3",
            "kept": kept,
            "chars": 100,
            "chars_kept": chars_kept or [100 if k else 0 for k in kept],
        }
    )


def test_retention_table_counts_documents_and_characters():
    table = retention_table(_scores("indic_web.hi", "hi", [True] * 8 + [False] * 2, [50] * 8 + [0] * 2))
    assert list(table.columns) == [
        "slice", "lang", "register", "filter", "variant", "threshold", "n_docs", "kept", "retention",
        "chars_retention", "ci_low", "ci_high", "label", "source_filtering",
    ]  # fmt: skip
    (row,) = table.to_dict("records")
    assert (row["n_docs"], row["kept"], row["retention"], row["chars_retention"]) == (10, 8, 0.8, 0.4)
    assert row["ci_low"] == pytest.approx(0.4902, abs=1e-4) and row["ci_high"] == pytest.approx(0.9433, abs=1e-4)
    all_kept = retention_table(_scores("en_global", "en", [True] * 3)).iloc[0]
    assert all_kept["ci_high"] == 1.0 and 0 < all_kept["ci_low"] < 1


def test_decide_applies_both_rules():
    def table(*parts):
        return retention_table(pd.concat([_scores(*part) for part in parts]))

    def kept(n):
        return [True] * n + [False] * (100 - n)

    full = table(
        ("en_global", "en", kept(80)),
        ("en_indian", "en", kept(76)),
        ("indic_web.hi", "hi", kept(65)),
        ("pralekha.en.hi", "en", kept(60)),
        ("pralekha.hi", "hi", kept(50)),
    )
    half_b = table(("pralekha.en.hi", "en", kept(62)), ("pralekha.hi", "hi", kept(58)))
    rows = {(r["rule"], r["slice"], r["reference"]): r for r in decide(full, half_b)}
    assert rows["material_bias", "indic_web.hi", "en_global"]["result"] is True
    assert rows["material_bias", "en_indian", "en_global"]["result"] is False
    assert rows["material_bias", "pralekha.hi", "en_global"]["result"] is True
    # the 5-point rule: Indian English against global English, and Indic against its own English pair (half B)
    assert rows["recipe_acceptable", "en_indian", "en_global"]["result"] is True
    assert rows["recipe_acceptable", "pralekha.en", "en_global"]["result"] is False  # PIB English, pooled
    assert rows["recipe_acceptable", "pralekha.hi", "pralekha.en.hi (half B)"]["result"] is True
    assert rows["recipe_acceptable", "en_indian", "pralekha.en"]["result"] is False  # the extra comparison
    assert ("recipe_acceptable", "indic_web.hi", "en_global") not in rows  # not matched in quality


def test_retention_table_labels_the_columns_and_the_source_filtering():
    def one(slice_name, filter_name, variant):
        scores = _scores(slice_name, "en", [True], variant=variant).assign(filter=filter_name)
        (row,) = retention_table(scores).to_dict("records")
        return row["label"], row["source_filtering"]

    assert one("en_global", "gopher_quality", "english-original") == ("datatrove 0.11.0 defaults", "pre-filtered")
    assert one("en_indian", "c4_default", "english-original") == ("datatrove 0.11.0 defaults", "pre-filtered")
    assert one("indic_web.hi", "c4_fineweb", "english-original")[0] == "datatrove 0.11.0, FineWeb C4 arguments"
    assert one("pralekha.en.hi", "edu", "english-original") == ("FineWeb-Edu int_score>=3", "raw")
    assert one("en_parliament", "edu", "script-aware") == ("FineWeb-Edu int_score>=3", "raw")
    assert one("hinglish", "gopher_quality", "script-aware") == ("ours, script-aware profile", "raw")
    assert one("pralekha.hi", "gopher_quality", "english-ours") == ("ours, English profile", "raw")


def _table(variant, filter_name="edu", **retained):
    """Retention of 100 documents per slice; ``retained`` maps a slice (``__`` for the dot) to the number kept."""
    parts = []
    for name, n in retained.items():
        scores = _scores(name.replace("__", "."), "hi" if "__hi" in name else "en", [True] * n + [False] * (100 - n))
        parts.append(scores.assign(variant=variant, filter=filter_name))
    return retention_table(pd.concat(parts))


def _rows(table):
    return {(r["rule"], r["slice"], r["reference"]): r for r in decide(table, table.iloc[0:0])}


@pytest.mark.parametrize(
    ("global_kept", "material_decidable", "recipe_decidable"),
    [(15, True, True), (14, False, True), (6, False, True), (5, False, False), (0, False, False)],
)
def test_decide_says_when_a_rule_cannot_be_decided(global_kept, material_decidable, recipe_decidable):
    rows = _rows(_table("english-original", en_global=global_kept, en_indian=1, indic_web__hi=0))
    bias = rows["material_bias", "indic_web.hi", "en_global"]
    recipe = rows["recipe_acceptable", "en_indian", "en_global"]
    assert (bias["decidable"], recipe["decidable"]) == (material_decidable, recipe_decidable)
    for row, decidable in ((bias, material_decidable), (recipe, recipe_decidable)):
        assert isinstance(row["result"], bool) if decidable else row["result"] == "not decidable"
    assert (bias["n_docs"], bias["reference_n"]) == (100, 100)
    assert bias["reference_retention"] == global_kept / 100
    assert recipe["ratio"] == (round(0.01 / (global_kept / 100), 6) if global_kept else None)


@pytest.mark.parametrize(
    ("filter_name", "variant", "basis"),
    [
        ("edu", "script-aware", "per-language thresholds"),
        ("edu", "english-original", "same threshold"),
        ("c4_default", "script-aware", "same threshold"),
    ],
)
def test_decide_labels_the_threshold_basis(filter_name, variant, basis):
    rows = _rows(_table(variant, filter_name, en_global=80, indic_web__hi=60))
    assert rows["material_bias", "indic_web.hi", "en_global"]["threshold_basis"] == basis


def test_decide_marks_comparisons_across_the_source_filtering_line():
    table = _table("english-original", "gopher_quality", en_global=80, en_indian=80, en_parliament=40)
    rows = {row["slice"]: row for row in decide(table, table.iloc[:0]) if row["rule"] == "material_bias"}
    assert rows["en_indian"]["reference_source_filtering"] == "pre-filtered" and not rows["en_indian"]["confounded"]
    assert rows["en_parliament"]["source_filtering"] == "raw" and rows["en_parliament"]["confounded"]


def test_failed_rules_counts_the_first_failing_rule_per_slice_and_variant():
    rows = _scores("indic_web.hi", "hi", kept=[True, False, False, False])
    rows["failed"] = [None, "gopher_stop_words", "gopher_stop_words", "gopher_alpha_ratio"]
    table = failed_rules(rows).set_index("failed")
    assert list(table.index) == ["gopher_stop_words", "gopher_alpha_ratio"]  # most frequent first
    assert table.loc["gopher_stop_words", ["n_failed", "n_docs", "share_of_docs"]].tolist() == [2, 4, 0.5]
    assert set(table["slice"]) == {"indic_web.hi"} and set(table["source_filtering"]) == {"pre-filtered"}


def test_summary_line_counts_material_bias_over_the_same_pairs_before_and_after():
    def row(variant, slice_name, result, rule="material_bias"):
        return {"rule": rule, "filter": "edu", "variant": variant, "slice": slice_name, "result": result}

    rows = [
        row("english-original", "a", True),
        row("script-aware", "a", False),
        row("english-original", "b", True),  # no script-aware row: an uncalibrated language is not "fixed"
        row("english-original", "c", "not decidable"),
        row("script-aware", "c", False),
        row("english-original", "a", True, "recipe_acceptable"),
    ]
    assert summary_line(rows) == (
        "material bias, over the 1 (filter, slice) pairs decidable both ways: 1 before the script-aware fix, 0 after"
    )


def test_english_and_hinglish_script_aware_classifier_rows_are_not_called_per_language():
    slices = {"en_global": "en", "en_indian": "en", "hinglish": "hi-Latn", "indic_web.ur": "ur"}
    table = retention_table(
        pd.concat([_scores(name, lang, [True] * 5, variant="script-aware") for name, lang in slices.items()])
    )
    labels = dict(zip(table["slice"], table["label"], strict=True))
    assert labels["en_global"] == labels["en_indian"] == labels["hinglish"] == "FineWeb-Edu int_score>=3"
    assert labels["indic_web.ur"] == "per-language thresholds"
    rows = {row["slice"]: row for row in decide(table, table.iloc[:0]) if row["rule"] == "material_bias"}
    for name, basis, label in [
        ("en_indian", "same threshold", "FineWeb-Edu int_score>=3"),
        ("hinglish", "same threshold", "FineWeb-Edu int_score>=3"),
        ("indic_web.ur", "per-language thresholds", "per-language thresholds"),
    ]:
        assert (rows[name]["threshold_basis"], rows[name]["label"]) == (basis, label), name


def test_first_failing_rule_is_saved_per_variant():
    pytest.importorskip("datatrove")
    docs = _docs([("d1", INDIC_DOC, "indic_web.hi", "hi", "web", None, None)])
    failed = heuristic_rows(docs, {"hi": ["के", "है", "में", "से"]}).set_index(["filter", "variant"])["failed"]
    assert failed["c4_default", "english-original"] == "too_few_sentences"  # datatrove's own reason
    assert failed["c4_default", "english-ours"] == "min_sentences"
    assert failed["gopher_quality", "english-original"].startswith("gopher_")
    assert pd.isna(failed["c4_default", "script-aware"])
    edu = edu_rows(docs, np.array([1.0], dtype=np.float32), {"hi": 0.5}).set_index("variant")["failed"]
    assert edu["english-original"] == "below_threshold" and pd.isna(edu["script-aware"])


# ------------------------------------------------------------------------------------------------------ resume, score


def _no_stream(*args, **kwargs):
    raise AssertionError("streamed again")


def test_draw_resumes_finished_groups(cfg, tmp_path, monkeypatch):
    out = tmp_path / "out"
    first = draw_slices(cfg, out)
    spare = (out / "manifests" / "spare_ids.json").read_text()
    monkeypatch.setattr(e5, "_stream", _no_stream)
    assert draw_slices(cfg, out) == first  # nothing is streamed again
    assert (out / "manifests" / "spare_ids.json").read_text() == spare


@pytest.mark.parametrize(
    "change",
    [
        lambda cfg, out: cfg.update(seed=1),
        lambda cfg, out: cfg["pralekha"].update(revision="9" * 40),
        lambda cfg, out: cfg["indic_web"].update(buffer=5),
        lambda cfg, out: cfg["english"].update(docs_per_slice=11),
        lambda cfg, out: (out / "stopwords.hi.parquet").unlink(),
        lambda cfg, out: (out / "manifests" / "spare_ids.json").unlink(),
    ],
    ids=["seed", "revision", "buffer", "count", "missing-parquet", "missing-spare-ids"],
)
def test_draw_redraws_a_group_that_no_longer_matches(cfg, tmp_path, monkeypatch, change):
    out = tmp_path / "out"
    draw_slices(cfg, out)
    change(cfg, out)
    monkeypatch.setattr(e5, "_stream", _no_stream)
    with pytest.raises(AssertionError, match="streamed again"):
        draw_slices(cfg, out)


def test_a_redraw_that_dies_leaves_no_stale_spare_ids(cfg, tmp_path, monkeypatch):
    out = tmp_path / "out"
    draw_slices(cfg, out)
    cfg["english"].update(docs_per_slice=11)
    write = e5._write_slice

    def dies(out, name, documents, record):
        if name == "en_indian":
            raise OSError("disk full")
        return write(out, name, documents, record)

    monkeypatch.setattr(e5, "_write_slice", dies)
    with pytest.raises(OSError, match="disk full"):
        draw_slices(cfg, out)
    assert not (out / "manifests" / "spare_ids.json").exists()  # it would name spares of the old draw


def test_load_slices_takes_only_the_configs_slices(cfg, tmp_path):
    out = tmp_path / "out"
    paths = draw_slices(cfg, out)
    (out / "indic_web.ta.parquet").write_bytes(paths["indic_web.hi"].read_bytes())  # left from another config
    with pytest.warns(UserWarning, match="indic_web.ta"):
        frames, manifests = load_slices(out, cfg)
    assert set(frames) == set(manifests) == set(paths)
    (out / "indic_web.ta.parquet").unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_slices(out, cfg)
    paths["hinglish"].unlink()
    with pytest.raises(FileNotFoundError, match="hinglish"):
        load_slices(out, cfg)


def test_score_writes_heuristics_first_and_records_the_run(cfg, tmp_path, monkeypatch):
    pytest.importorskip("datatrove")
    from bda.filters import edu

    class Broken:
        def __init__(self, **kwargs):
            raise RuntimeError("no model")

    class Fake:
        def __init__(self, **kwargs):
            pass

        def scores(self, texts):
            return np.zeros(len(texts), dtype=np.float32)

        def input_shares(self, texts):
            return {"docs": len(texts)}

    slices, out = tmp_path / "out", tmp_path / "results"
    draw_slices(cfg, slices)
    monkeypatch.setattr(edu, "EduClassifier", Broken)
    with pytest.raises(RuntimeError, match="no model"):
        e5.score(slices, out, cfg, device="cpu")
    assert (out / "heuristic_scores.parquet").exists() and (out / "retention_heuristics.csv").exists()

    monkeypatch.setattr(edu, "EduClassifier", Fake)
    e5.score(slices, out, cfg, device="cpu")
    setup = json.loads((out / "setup.json").read_text())
    assert setup["seed"] == 1234 and len(setup["code_commit"]) >= 7 and setup["chip"]
    assert setup["source_filtering"]["en_global"] == "pre-filtered"
    shares = json.loads((out / "edu_input.json").read_text())["by_slice"]
    assert shares["indic_web.hi"]["docs"] == 6 and "stopwords.hi" not in shares
    assert "failed" in pd.read_parquet(out / "scores.parquet").columns
    for name in ("retention", "retention_half_b", "failed_rules"):
        assert set(pd.read_csv(out / f"{name}.csv")["tag"]) <= {"measured"}, name
    assert json.loads((out / "thresholds.json").read_text())["hi"]["status"] == "uncalibrated"
    decision = json.loads((out / "decision.json").read_text())
    assert decision["uncalibrated"] == ["hi"]
    assert all(row["result"] == "not decidable" for row in decision["rows"] if row["filter"] == "edu")
    # the aggregate files can be written again from the saved scores, without the classifier
    names = ("retention.csv", "retention_half_b.csv", "failed_rules.csv", "decision.json")
    written = {name: (out / name).read_text() for name in names}
    for name in names:
        (out / name).unlink()
    monkeypatch.setattr(edu, "EduClassifier", Broken)
    e5.main(["tables", "--results", str(out)])
    assert {name: (out / name).read_text() for name in names} == written
