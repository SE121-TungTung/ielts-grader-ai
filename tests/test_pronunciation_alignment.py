"""
Regression tests cho phoneme alignment (không cần load model wav2vec2 nếu có thể).
Chạy: python -m pytest tests/test_pronunciation_alignment.py -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from unittest.mock import patch

from src.pronunciation import (  # noqa: E402
    align_phonemes_dtw,
    compute_practice_score,
    _ctc_viterbi_align,
)
from src.pronunciation_analysis import linking, contracted_words, scorer  # noqa: E402


def _summary(res):
    return [(r["phoneme_expected"], r["phoneme_actual"], r["error_type"]) for r in res]


def test_breathe_missing_final_eth():
    # Ca thực tế: model nghe "bɹi", expected "bɹˈiːð"
    res = align_phonemes_dtw("bɹi", "bɹˈiːð")
    s = _summary(res)
    assert s[0] == ("b", "b", "correct")
    assert s[1] == ("ɹ", "ɹ", "correct")
    # i vs iː: đúng âm, chỉ thiếu độ dài → không được là deletion
    assert s[2][0] == "iː" and s[2][1] == "i"
    assert s[2][2] != "deletion"
    # ð cuối bị nuốt
    assert s[3] == ("ð", None, "deletion")
    assert len(s) == 4
    assert compute_practice_score(res) >= 60


def test_perfect_match():
    res = align_phonemes_dtw("kæt", "kˈæt")
    assert all(r["error_type"] == "correct" for r in res)
    assert compute_practice_score(res) == 100


def test_substitution_th_to_t():
    res = align_phonemes_dtw("tɪŋk", "θˈɪŋk")
    assert _summary(res)[0] == ("θ", "t", "substitution")
    assert sum(r["error_type"] == "correct" for r in res) == 3


def test_insertion_extra_phoneme():
    res = align_phonemes_dtw("kæts", "kˈæt")
    assert res[-1]["error_type"] == "insertion"
    assert res[-1]["phoneme_actual"] == "s"


def test_empty_actual_all_deletion():
    res = align_phonemes_dtw("", "kˈæt")
    assert all(r["error_type"] == "deletion" for r in res)
    assert len(res) == 3


def test_no_free_prefix_skip():
    # Trước đây DTW cho bỏ qua đầu expected miễn phí → ghép sai về cuối chuỗi
    res = align_phonemes_dtw("ab", "abcd".replace("c", "k").replace("d", "t"))
    s = _summary(res)
    assert s[0][2] != "deletion" or s[0][0] != "a"


def test_ctc_viterbi_align_monotonic_spans():
    # T = 12 frames, V = 5 tokens (blank=0, k=1, æ=2, t=3)
    log_probs = np.full((12, 5), -5.0, dtype=np.float64)
    # blank around edges and transitions, strong peaks for tokens 1, 2, 3
    log_probs[0, 0] = -0.1
    log_probs[1:4, 1] = -0.05
    log_probs[4, 0] = -0.1
    log_probs[5:8, 2] = -0.05
    log_probs[8, 0] = -0.1
    log_probs[9:11, 3] = -0.05
    log_probs[11, 0] = -0.1

    spans = _ctc_viterbi_align(log_probs, [1, 2, 3], blank_id=0)
    assert len(spans) == 3
    for idx, (sf, ef, lp) in enumerate(spans):
        assert sf <= ef
        assert lp > -1.0
        if idx > 0:
            assert sf > spans[idx - 1][1]


def test_linking_strict_all_four_types():
    # 1. consonant_vowel: "turn off" -> /tɜːn ɒf/
    res_cv_ok = linking.analyze("tɜːnɒf", "tɜːn ɒf", "turn off", target_type="phrase")
    assert res_cv_ok.score == 100
    assert res_cv_ok.details[0]["reason"] == "linked"

    res_cv_fail = linking.analyze("tɜːʔɒf", "tɜːn ɒf", "turn off", target_type="phrase")
    assert res_cv_fail.score == 0
    assert res_cv_fail.details[0]["is_correct"] is False

    # 2. gemination: "black cat" -> /blæk kæt/
    res_gem_ok = linking.analyze("blækæt", "blæk kæt", "black cat", target_type="phrase")
    assert res_gem_ok.score == 100
    assert res_gem_ok.details[0]["reason"] == "gemination_merged"

    res_gem_fail = linking.analyze("blækkæt", "blæk kæt", "black cat", target_type="phrase")
    assert res_gem_fail.score == 0
    assert res_gem_fail.details[0]["reason"] == "double_release_detected"

    # 3. intrusive_j: "see it" -> /siː ɪt/
    res_int_ok = linking.analyze("siːjɪt", "siː ɪt", "see it", target_type="phrase")
    assert res_int_ok.score == 100
    assert res_int_ok.details[0]["reason"] == "intrusive_glide_detected"

    res_int_fail = linking.analyze("siːʔɪt", "siː ɪt", "see it", target_type="phrase")
    assert res_int_fail.score == 0
    assert res_int_fail.details[0]["reason"] == "glottal_stop_or_break"

    # 4. elision: "next month" -> /nekst mʌnθ/ -> /neksmʌnθ/ or /nekstmʌnθ/
    res_el_ok = linking.analyze("neksmʌnθ", "nekst mʌnθ", "next month", target_type="phrase")
    assert res_el_ok.score == 100
    assert res_el_ok.details[0]["reason"] == "elision_applied"

    res_el_fail = linking.analyze("neksəmə", "nekst mʌnθ", "next month", target_type="phrase")
    assert res_el_fail.score == 0
    assert res_el_fail.details[0]["reason"] == "elision_broken_or_epenthesis"


def test_contracted_words_actual_verification():
    # Mock get_expected_ipa so test does not depend on system eSpeak binary
    ipa_map = {
        "i'm": "aɪm",
        "i am": "aɪ æm",
    }
    with patch("src.pronunciation_analysis.contracted_words.get_expected_ipa", side_effect=lambda txt, accent="US": ipa_map.get(txt.lower(), "N/A")):
        ok = contracted_words.analyze("aɪmhæpi", "I'm happy", target_type="sentence")
        assert ok.score == 100
        assert ok.details[0]["is_correct"] is True

        full_instead = contracted_words.analyze("aɪæmhæpi", "I'm happy", target_type="sentence")
        assert full_instead.score == 0
        assert full_instead.details[0]["is_correct"] is False
        assert full_instead.details[0]["reason"] == "pronounced_full_form_instead"

        missing = contracted_words.analyze("", "I'm happy", target_type="sentence")
        assert missing.score == 0
        assert missing.details[0]["is_correct"] is False


def test_scorer_wires_rule_feedback_and_ipa_mode():
    mock_ipa = {
        "actual_ipa": "tɪŋk",
        "expected_ipa": "θˈɪŋk",
        "phoneme_timestamps": [],
        "word_timestamps": [],
        "audio_duration": 0.5,
    }
    with patch("src.pronunciation_analysis.scorer.grade_pronunciation_advanced", return_value=mock_ipa):
        res_word = scorer.run_full_assessment("dummy.wav", "think", target_type="word", accent="US")
        assert "Hướng dẫn khẩu hình chi tiết" in res_word.feedback_text
        assert "/t/" in res_word.feedback_text and "/θ/" in res_word.feedback_text

    mock_single_ipa = {
        "actual_ipa": "ɡ",
        "expected_ipa": "g",
        "phoneme_timestamps": [],
        "word_timestamps": [],
        "audio_duration": 0.3,
    }
    with patch("src.pronunciation_analysis.scorer.grade_pronunciation_advanced", return_value=mock_single_ipa):
        res_ipa = scorer.run_full_assessment("dummy.wav", "g", target_type="ipa", accent="US")
        assert res_ipa.weights_used == {"individual_sounds": 1.0}
        assert res_ipa.overall_score == 100
        assert res_ipa.component_scores["word_stress"] is None
