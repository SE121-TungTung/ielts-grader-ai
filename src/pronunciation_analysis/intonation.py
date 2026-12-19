"""
Component 5: Intonation (Ngữ điệu) — Weight 10%
F0 contour shape analysis: rising/falling/flat.
Chỉ áp dụng cho target_type="sentence".
"""

import numpy as np
from . import ComponentResult

try:
    from src.pronunciation import _extract_f0_peaks, _PARSELMOUTH_AVAILABLE
except ImportError:
    from pronunciation import _extract_f0_peaks, _PARSELMOUTH_AVAILABLE


def _detect_expected_pattern(target_text: str) -> str:
    """
    Xác định intonation pattern kỳ vọng từ punctuation.
    """
    text = target_text.strip()
    if text.endswith("?"):
        # Yes/No question → rising; Wh-question → falling
        wh_words = {"what", "where", "when", "which", "who", "whom", "whose", "why", "how"}
        first_word = text.split()[0].lower().rstrip("?")
        if first_word in wh_words:
            return "falling"  # Wh-question
        return "rising"       # Yes/No question
    elif text.endswith("!"):
        return "falling"      # Exclamation → strong falling
    elif text.endswith(","):
        return "rising"       # Continuation → slight rising
    else:
        return "falling"      # Statement → falling


def _analyze_f0_contour(f0_frames: list[float]) -> dict:
    """
    Phân tích F0 contour shape.

    Returns:
        {
            "actual_pattern": "rising" | "falling" | "flat",
            "f0_start": float,    # F0 trung bình 30% đầu
            "f0_end": float,      # F0 trung bình 30% cuối
            "f0_change_ratio": float,  # (end - start) / start
        }
    """
    voiced = [v for v in f0_frames if v > 0]
    if len(voiced) < 5:
        return {
            "actual_pattern": "flat",
            "f0_start": 0.0,
            "f0_end": 0.0,
            "f0_change_ratio": 0.0,
        }

    # Lấy 30% đầu và 30% cuối
    n = len(voiced)
    segment = max(1, int(n * 0.3))
    f0_start = float(np.mean(voiced[:segment]))
    f0_end = float(np.mean(voiced[-segment:]))

    if f0_start == 0:
        ratio = 0.0
    else:
        ratio = (f0_end - f0_start) / f0_start

    # Thresholds
    RISE_THRESHOLD = 0.08    # > 8% increase → rising
    FALL_THRESHOLD = -0.08   # < -8% decrease → falling

    if ratio > RISE_THRESHOLD:
        pattern = "rising"
    elif ratio < FALL_THRESHOLD:
        pattern = "falling"
    else:
        pattern = "flat"

    return {
        "actual_pattern": pattern,
        "f0_start": round(f0_start, 1),
        "f0_end": round(f0_end, 1),
        "f0_change_ratio": round(ratio, 3),
    }


def analyze(
    audio_path: str,
    target_text: str,
    target_type: str = "sentence",
) -> ComponentResult:
    """Phân tích ngữ điệu (rising/falling) dựa trên F0 contour."""

    if target_type in ("word", "ipa"):
        return ComponentResult(
            name="intonation", score=100, available=False,
            feedback="", warning="Intonation chỉ áp dụng cho câu.",
        )

    if not _PARSELMOUTH_AVAILABLE:
        return ComponentResult(
            name="intonation", score=100, available=False,
            warning="praat-parselmouth chưa được cài.",
            feedback="Không thể phân tích ngữ điệu.",
        )

    try:
        f0_frames = _extract_f0_peaks(audio_path)
        if not f0_frames:
            return ComponentResult(
                name="intonation", score=50, available=False,
                warning="Không trích xuất được F0.",
                feedback="Không đủ dữ liệu F0.",
            )

        expected_pattern = _detect_expected_pattern(target_text)
        contour = _analyze_f0_contour(f0_frames)
        actual_pattern = contour["actual_pattern"]

        # Scoring
        if actual_pattern == expected_pattern:
            score = 100
            feedback = f"Ngữ điệu đúng: {expected_pattern}."
        elif actual_pattern == "flat":
            # Flat thay vì rising/falling → penalty vừa
            score = 60
            feedback = (
                f"Ngữ điệu phẳng (flat). Kỳ vọng '{expected_pattern}'. "
                "Hãy thay đổi pitch ở cuối câu."
            )
        else:
            # Rising thay vì falling hoặc ngược lại → penalty nặng
            score = 30
            feedback = (
                f"Ngữ điệu ngược: phát âm '{actual_pattern}' "
                f"nhưng kỳ vọng '{expected_pattern}'. "
                "Kiểm tra xem câu là câu hỏi hay câu trần thuật."
            )

        details = [{
            "expected_pattern": expected_pattern,
            **contour,
        }]

        return ComponentResult(
            name="intonation",
            score=score,
            details=details,
            feedback=feedback,
        )

    except Exception as e:
        print(f"Intonation analysis error: {e}")
        return ComponentResult(
            name="intonation", score=50, available=False,
            warning=str(e), feedback="Lỗi phân tích ngữ điệu.",
        )
