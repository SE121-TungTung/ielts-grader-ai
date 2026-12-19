"""
Unit Tests for SCRUM-34: DTW Phoneme Alignment Engine
Chạy: python -m pytest scripts/test_pronunciation.py -v

NOTE: Test file import trực tiếp các hàm pure (DTW/scoring/feedback)
bằng cách mock torch/transformers trước khi import module, tránh load
Wav2Vec2 model (~1GB) mỗi lần chạy test.
"""
import sys
import os
from unittest.mock import MagicMock

# --- Mock heavy AI dependencies trước khi import pronunciation module ---
# Điều này cho phép test các hàm pure (tokenize_ipa, align_phonemes_dtw,
# compute_practice_score, generate_rule_feedback) mà không cần GPU/model.
_MOCKED_MODULES = [
    "torch", "transformers",
    "transformers.Wav2Vec2ForCTC",
    "transformers.AutoTokenizer",
    "transformers.Wav2Vec2FeatureExtractor",
    "librosa",
]
for mod_name in _MOCKED_MODULES:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

# Cũng mock subprocess để tránh gọi espeak-ng thật trong tests
import subprocess as _subprocess_real
_orig_run = _subprocess_real.run
def _mock_espeak(cmd, **kwargs):
    """Trả về IPA giả khi test gọi eSpeak."""
    mock = MagicMock()
    mock.returncode = 1  # Giả lập không tìm thấy eSpeak → "N/A"
    return mock

_subprocess_real.run = _mock_espeak

# Đảm bảo import được từ src/ khi chạy từ root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pronunciation import (
    tokenize_ipa,
    align_phonemes_dtw,
    compute_practice_score,
    generate_rule_feedback,
    _ipa_feature_distance,
)

# Khôi phục subprocess.run sau khi import xong
_subprocess_real.run = _orig_run


# ============================================================
# TEST: tokenize_ipa
# ============================================================

def test_tokenize_ipa_basic():
    """Tách phoneme đơn giản."""
    result = tokenize_ipa("kæt")
    assert result == ["k", "æ", "t"], f"Expected ['k','æ','t'], got {result}"

def test_tokenize_ipa_with_stress():
    """Giữ stress marks trong tokens."""
    result = tokenize_ipa("ˈstʌdənt")
    assert "ˈ" in result
    assert "s" in result
    assert "t" in result

def test_tokenize_ipa_diphthongs():
    """Diphthong phải là 1 token, không bị split."""
    result = tokenize_ipa("eɪm")   # 'aim'
    assert "eɪ" in result, f"Expected diphthong 'eɪ' as one token, got {result}"
    assert "ɪ" not in result or result.index("eɪ") >= 0

def test_tokenize_ipa_affricates():
    """Affricate tʃ phải là 1 token."""
    result = tokenize_ipa("tʃɪn")   # 'chin'
    assert "tʃ" in result, f"Expected affricate 'tʃ' as one token, got {result}"

def test_tokenize_ipa_empty():
    """Chuỗi rỗng → list rỗng."""
    assert tokenize_ipa("") == []
    assert tokenize_ipa("N/A") == []
    assert tokenize_ipa("Error") == []


# ============================================================
# TEST: IPA feature distance
# ============================================================

def test_feature_distance_identical():
    """Cùng phoneme → distance = 0."""
    assert _ipa_feature_distance("p", "p") == 0.0
    assert _ipa_feature_distance("t", "t") == 0.0

def test_feature_distance_voicing_pair():
    """p/b chỉ khác voicing → distance nhỏ."""
    d_pb = _ipa_feature_distance("p", "b")
    d_pt = _ipa_feature_distance("p", "t")
    assert d_pb < d_pt, "p/b (voicing only) phải gần nhau hơn p/t (place khác)"

def test_feature_distance_consonant_vowel():
    """Consonant vs vowel → distance gần 1."""
    d = _ipa_feature_distance("p", "æ")
    assert d >= 0.8, f"Consonant vs vowel phải có distance ≥ 0.8, got {d}"


# ============================================================
# TEST: align_phonemes_dtw
# ============================================================

def test_align_perfect_match():
    """Hai chuỗi IPA giống nhau → tất cả is_correct=True."""
    results = align_phonemes_dtw("kæt", "kæt")
    for r in results:
        assert r["is_correct"] == True, f"Perfect match phải all correct: {r}"
    assert all(r["error_type"] == "correct" for r in results)

def test_align_deletion_final_t():
    """'studen' (không có /t/ cuối) → phải có deletion error."""
    # expected: 'student' → /ˈstjuːdənt/
    # actual:   'studen'  → /ˈstjuːdən/ (thiếu /t/ cuối)
    results = align_phonemes_dtw("ˈstjuːdən", "ˈstjuːdənt")
    error_types = [r["error_type"] for r in results]
    assert "deletion" in error_types, (
        f"'studen' vs 'student' phải có deletion error, got error_types={error_types}"
    )

def test_align_substitution_th_to_d():
    """Substitution: /ð/ → /d/ (lỗi phổ biến của người học VN)."""
    results = align_phonemes_dtw("dɪs", "ðɪs")
    error_types = [r["error_type"] for r in results]
    assert "substitution" in error_types, (
        f"/ð/ → /d/ phải là substitution, got {error_types}"
    )
    # Tìm đúng cặp
    sub = next((r for r in results if r["error_type"] == "substitution"), None)
    assert sub is not None
    assert sub["phoneme_expected"] == "ð", f"Expected /ð/ but got {sub['phoneme_expected']}"
    assert sub["phoneme_actual"] == "d", f"Expected actual /d/ but got {sub['phoneme_actual']}"

def test_align_empty_actual():
    """Actual IPA rỗng → tất cả là deletion."""
    results = align_phonemes_dtw("N/A", "kæt")
    assert all(r["error_type"] == "deletion" for r in results), (
        f"Empty actual phải all deletion, got {[r['error_type'] for r in results]}"
    )


# ============================================================
# TEST: compute_practice_score
# ============================================================

def test_score_perfect():
    """Perfect match → score ≥ 90."""
    results = align_phonemes_dtw("kæt", "kæt")
    score = compute_practice_score(results)
    assert score >= 90, f"Perfect match phải ≥ 90, got {score}"

def test_score_with_deletion():
    """Có deletion → score ≤ 90 (penalty -10/deletion)."""
    results = align_phonemes_dtw("ˈstjuːdən", "ˈstjuːdənt")
    score = compute_practice_score(results)
    # 1 deletion = -10 điểm → score phải < 100
    assert score < 100, f"Audio với deletion phải < 100, got {score}"
    assert score <= 90, f"Audio với deletion phải ≤ 90, got {score}"

def test_score_clamp_zero():
    """Nhiều lỗi → score không âm."""
    bad_results = [
        {"error_type": "deletion", "is_correct": False},
        {"error_type": "deletion", "is_correct": False},
        {"error_type": "substitution", "is_correct": False},
        {"error_type": "substitution", "is_correct": False},
        {"error_type": "substitution", "is_correct": False},
        {"error_type": "insertion", "is_correct": False},
        {"error_type": "deletion", "is_correct": False},
        {"error_type": "deletion", "is_correct": False},
        {"error_type": "deletion", "is_correct": False},
        {"error_type": "deletion", "is_correct": False},
    ]
    score = compute_practice_score(bad_results)
    assert score >= 0, f"Score không được âm, got {score}"

def test_score_no_errors():
    """Không lỗi nào → 100."""
    good = [{"error_type": "correct", "is_correct": True} for _ in range(5)]
    assert compute_practice_score(good) == 100


# ============================================================
# TEST: generate_rule_feedback
# ============================================================

def test_feedback_perfect():
    """Không lỗi → feedback tích cực."""
    results = [{"error_type": "correct", "is_correct": True,
                "phoneme_expected": "k", "phoneme_actual": "k"} for _ in range(3)]
    summary = {"correct": 3, "deletion": 0, "substitution": 0, "insertion": 0, "stress_error": 0}
    fb = generate_rule_feedback(summary, results)
    assert "Tuyệt" in fb or "tuyệt" in fb or "chuẩn" in fb, \
        f"Perfect feedback phải tích cực, got: {fb}"

def test_feedback_deletion():
    """Có deletion → feedback mention âm bị nuốt."""
    results = [
        {"error_type": "deletion", "is_correct": False,
         "phoneme_expected": "t", "phoneme_actual": None},
    ]
    summary = {"correct": 5, "deletion": 1, "substitution": 0, "insertion": 0, "stress_error": 0}
    fb = generate_rule_feedback(summary, results)
    assert "/t/" in fb, f"Deletion feedback phải mention /t/, got: {fb}"
    assert "nuốt" in fb.lower(), f"Deletion feedback phải mention 'nuốt', got: {fb}"

def test_feedback_substitution():
    """Substitution → feedback mention cả 2 phoneme."""
    results = [
        {"error_type": "substitution", "is_correct": False,
         "phoneme_expected": "ð", "phoneme_actual": "d"},
    ]
    summary = {"correct": 4, "deletion": 0, "substitution": 1, "insertion": 0, "stress_error": 0}
    fb = generate_rule_feedback(summary, results)
    assert "/d/" in fb and "/ð/" in fb, f"Substitution feedback phải mention cả /d/ và /ð/, got: {fb}"

def test_feedback_max_5_items():
    """Nhiều lỗi → tối đa 5 điểm được liệt kê."""
    results = [
        {"error_type": "deletion", "is_correct": False,
         "phoneme_expected": f"p{i}", "phoneme_actual": None}
        for i in range(10)
    ]
    summary = {"correct": 0, "deletion": 10, "substitution": 0, "insertion": 0, "stress_error": 0}
    fb = generate_rule_feedback(summary, results)
    # Đếm bullets
    bullet_count = fb.count("•")
    assert bullet_count <= 5, f"Feedback phải có ≤ 5 bullets, got {bullet_count}"


# ============================================================
# Main runner
# ============================================================
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
