"""
Component 1: Individual Sounds (Âm vị) — Weight 30%
Wrapper quanh DTW phoneme alignment engine đã có trong pronunciation.py.
"""

import os
from . import ComponentResult

try:
    from src.pronunciation import (
        align_phonemes_dtw,
        compute_practice_score,
        fuse_dtw_with_gop,
    )
except ImportError:
    from pronunciation import (
        align_phonemes_dtw,
        compute_practice_score,
        fuse_dtw_with_gop,
    )


def analyze(
    actual_ipa: str,
    expected_ipa: str,
    phoneme_gop: list[dict] | None = None,
) -> ComponentResult:
    """
    Phân tích từng âm vị: substitution, deletion, insertion.
    Tùy chọn kết hợp GOP từ forced alignment để giảm báo lỗi nhầm.

    Returns:
        ComponentResult với score 0-100, details = list phoneme alignment results.
    """
    results = align_phonemes_dtw(actual_ipa, expected_ipa)
    gop_enabled = os.getenv("PRONUNCIATION_GOP_FUSION", "true").lower() == "true"
    if phoneme_gop and gop_enabled:
        results = fuse_dtw_with_gop(results, phoneme_gop)
    score = compute_practice_score(results)

    # Sinh feedback tiếng Việt ngắn gọn cho component này
    errors = [r for r in results if r.get("error_type") != "correct"]
    if not errors:
        feedback = "Các âm vị được phát âm chính xác."
    else:
        lines = []
        for r in errors[:3]:  # Max 3 lỗi
            et = r.get("error_type", "")
            ep = r.get("phoneme_expected", "")
            ap = r.get("phoneme_actual", "")
            if et == "deletion":
                lines.append(f"Nuốt âm /{ep}/")
            elif et == "substitution":
                lines.append(f"/{ap}/ thay vì /{ep}/")
            elif et == "insertion":
                lines.append(f"Thêm âm /{ap}/ thừa")
        feedback = "Lỗi âm vị: " + "; ".join(lines) + "."

    return ComponentResult(
        name="individual_sounds",
        score=score,
        details=results,
        feedback=feedback,
    )
