"""
Regression tests cho phoneme alignment (không cần load model wav2vec2 nếu có thể).
Chạy: python -m pytest tests/test_pronunciation_alignment.py -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.pronunciation import align_phonemes_dtw, compute_practice_score  # noqa: E402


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
