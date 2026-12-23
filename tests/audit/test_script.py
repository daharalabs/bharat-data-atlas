import pytest

from bda.audit.script import script_profile, script_purity


def test_purity_of_half_devanagari_half_latin():
    assert 0.4 < script_purity("नमस्ते world", "Devanagari") < 0.7


def test_profile_shares_ignore_common_and_inherited():
    profile = script_profile("कख ab, 12।\u200d")  # danda is Common, ZWJ is Inherited
    assert profile == {"Devanagari": 0.5, "Latin": 0.5}


def test_profile_of_text_with_no_script_characters():
    assert script_profile(" 123 !?") == {}
    assert script_purity(" 123 !?", "Latin") == 0.0


def test_unlisted_script_counts_as_other():
    assert script_profile("ᚠ")["Other"] == 1.0


def test_unknown_expected_script_is_rejected():
    with pytest.raises(ValueError, match="Devnagari"):
        script_purity("क", "Devnagari")
