"""The FineWeb-Edu classifier wrapper. Fixture text is written here."""

import numpy as np
import pytest

from bda.filters.edu import EDU_ID, EDU_REVISION, int_score


def test_pinned_classifier():
    assert EDU_ID == "HuggingFaceFW/fineweb-edu-classifier"
    assert EDU_REVISION == "284663cbb2dabf9bda30d8f8cc49601251ee1631"


@pytest.mark.parametrize(("score", "expected"), [(2.5, 2), (3.5, 4), (2.51, 3), (-1.0, 0), (7.0, 5), (0.0, 0)])
def test_int_score_rounding(score, expected):
    assert int_score(score) == expected  # Python's round: half to even, as in FineWeb-Edu's own code


@pytest.mark.net
@pytest.mark.slow
def test_edu_classifier_smoke():
    pytest.importorskip("transformers")
    from bda.filters.edu import EduClassifier

    short = "The water cycle moves water from the oceans to the air and back again."
    long = " ".join(["Photosynthesis lets plants turn light into chemical energy stored in sugar."] * 60)
    classifier = EduClassifier(device="cpu", batch=2)
    scores = classifier.scores([long, short])
    assert scores.shape == (2,) and scores.dtype == np.float32 and np.isfinite(scores).all()
    # batching sorts by length; the scores must come back in the order the texts went in
    alone = np.concatenate([classifier.scores([long]), classifier.scores([short])])
    assert np.allclose(scores, alone, atol=1e-3)
    assert classifier.scores([]).shape == (0,)
    shares = classifier.input_shares([long, short])
    assert shares["docs_truncated_share"] == 0.5 and 0.0 <= shares["unk_token_share"] < 0.01
