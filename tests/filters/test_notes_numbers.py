"""The numbers E5's NOTES quote that no other result file holds. Fixture text is written here."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("datatrove")

from bda.filters.notes_numbers import main

ROW = "| the minister, | stated that | the scheme | of rural |"  # 5 pipes and a comma against 8 words
PROSE = "The minister stated that the scheme of rural roads would be extended to the villages of the district. " * 6
ZWJ = "\u200d"


def _parquet(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts}), path)


def test_notes_numbers_are_written_from_the_slices_and_the_sample(tmp_path):
    _parquet(tmp_path / "slices/en_parliament.parquet", ["\n".join([ROW] * 20), PROSE])
    _parquet(tmp_path / "slices/hinglish.parquet", ["yaar kya scene hai", "chalo " * 60, "ok"])
    _parquet(tmp_path / "e1/fineweb-2.ml.parquet", [f"\u0d05\u0d35\u0d28\u0d4d{ZWJ} \u0d7b", "\u0d7b\u0d7c"])
    out = tmp_path / "notes_numbers.json"
    main(["--slices", str(tmp_path / "slices"), "--e1", str(tmp_path / "e1"), "--out", str(out)])
    record = json.loads(out.read_text())
    assert record["tag"] == "measured"
    parliament = record["parliament_alpha_rule"]
    assert parliament["documents"] == 2 and parliament["failing_first"] == 1
    assert parliament["punctuation_token_share"] == pytest.approx(6 / 14, abs=1e-4)
    assert parliament["markdown_share_of_punctuation_tokens"] == pytest.approx(5 / 6, abs=1e-4)
    assert parliament["would_pass_without_punctuation_tokens"] == 1
    assert record["hinglish"] == {
        "documents": 3, "median_words": 4, "share_under_50_words": pytest.approx(2 / 3, abs=1e-4),
        "mean_chars": pytest.approx((18 + 360 + 2) / 3, abs=0.1),
    }  # fmt: skip
    sample = record["e1_malayalam_sample"]
    assert sample["documents"] == 2 and sample["zwj"] == 1 and sample["zwnj"] == sample["zwsp"] == 0
    assert sample["atomic_chillus"] == 3 and len(sample["sha256"]) == 64
    assert str(tmp_path) not in out.read_text()
