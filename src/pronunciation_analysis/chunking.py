"""
Component 6: Chunking / Rhythm (Chia đoạn) — Weight 5%
Kiểm tra pause/breath groups tại clause boundaries.
Chỉ áp dụng cho target_type="sentence".
"""

import re
import numpy as np
from . import ComponentResult


def _detect_clause_boundaries(target_text: str) -> list[int]:
    """
    Detect vị trí word index nên có pause (clause boundary).
    Dựa trên dấu câu: , ; : — ( )
    """
    words = target_text.strip().split()
    boundaries = []
    for i, word in enumerate(words):
        if any(word.endswith(p) for p in [",", ";", ":", "—", ")", "]"]):
            boundaries.append(i)  # Pause SAU word này
    return boundaries


def _detect_actual_pauses(audio_path: str, min_pause_sec: float = 0.15) -> list[dict]:
    """
    Detect pauses (silence gaps) trong audio dùng librosa.

    Returns:
        list[{"start": float, "end": float, "duration": float}]
    """
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)

        # Non-silent intervals (inverted = pauses)
        intervals = librosa.effects.split(y, top_db=35)
        if len(intervals) == 0:
            return []

        pauses = []
        for i in range(len(intervals) - 1):
            gap_start = intervals[i][1] / sr
            gap_end = intervals[i + 1][0] / sr
            gap_dur = gap_end - gap_start
            if gap_dur >= min_pause_sec:
                pauses.append({
                    "start": round(gap_start, 3),
                    "end": round(gap_end, 3),
                    "duration": round(gap_dur, 3),
                })

        return pauses

    except Exception as e:
        print(f"Pause detection error: {e}")
        return []


def _analyze_speech_rate(audio_path: str, total_words: int) -> dict:
    """
    Đánh giá tốc độ nói (words per minute).
    """
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)

        if duration <= 0:
            return {"wpm": 0, "rating": "unknown", "penalty": 0}

        wpm = (total_words / duration) * 60

        # IELTS speaking: normal range ~120-160 WPM
        if wpm < 80:
            return {"wpm": round(wpm), "rating": "too_slow", "penalty": 15}
        elif wpm < 120:
            return {"wpm": round(wpm), "rating": "slightly_slow", "penalty": 5}
        elif wpm <= 180:
            return {"wpm": round(wpm), "rating": "normal", "penalty": 0}
        elif wpm <= 220:
            return {"wpm": round(wpm), "rating": "slightly_fast", "penalty": 5}
        else:
            return {"wpm": round(wpm), "rating": "too_fast", "penalty": 15}

    except Exception as e:
        print(f"Speech rate error: {e}")
        return {"wpm": 0, "rating": "error", "penalty": 0}


def analyze(
    audio_path: str,
    target_text: str,
    target_type: str = "sentence",
) -> ComponentResult:
    """
    Phân tích chunking (chia đoạn, ngắt nhịp).
    Kiểm tra: meaningful pauses, speech rate.
    """
    if target_type in ("word", "ipa"):
        return ComponentResult(
            name="chunking", score=100, available=False,
            feedback="", warning="Chunking chỉ áp dụng cho câu.",
        )

    words = target_text.strip().split()
    n_words = len(words)

    if n_words <= 3:
        return ComponentResult(
            name="chunking", score=100,
            feedback="Câu ngắn — không cần kiểm tra chunking.",
        )

    try:
        # 1. Detect expected clause boundaries
        expected_boundaries = _detect_clause_boundaries(target_text)

        # 2. Detect actual pauses
        actual_pauses = _detect_actual_pauses(audio_path)

        # 3. Speech rate
        rate_info = _analyze_speech_rate(audio_path, n_words)

        # 4. Scoring
        score = 100
        details = []

        # Check: nếu có expected boundaries, actual phải có pauses
        if expected_boundaries and not actual_pauses:
            score -= 20
            details.append({
                "issue": "no_pauses_at_boundaries",
                "expected_pause_after_word": [words[i] for i in expected_boundaries if i < n_words],
            })

        # Check: nếu có expected boundaries, kiểm tra pause positions match
        # (simplified — proportional position matching)
        if expected_boundaries and actual_pauses:
            import librosa
            y, sr = librosa.load(audio_path, sr=16000)
            duration = librosa.get_duration(y=y, sr=sr)

            matched = 0
            for b_idx in expected_boundaries:
                expected_ratio = (b_idx + 1) / n_words
                expected_time = expected_ratio * duration

                # Tìm pause gần nhất
                closest = min(actual_pauses, key=lambda p: abs(p["start"] - expected_time))
                if abs(closest["start"] - expected_time) < duration * 0.15:
                    matched += 1

            boundary_accuracy = matched / len(expected_boundaries) if expected_boundaries else 1.0
            score = max(score - int((1 - boundary_accuracy) * 30), score - 30)
            details.append({
                "expected_boundaries": len(expected_boundaries),
                "matched_pauses": matched,
                "boundary_accuracy": round(boundary_accuracy, 2),
            })

        # Check: too many unnatural pauses (mid-word hesitations)
        if actual_pauses and n_words >= 5:
            expected_max_pauses = max(1, n_words // 4)
            if len(actual_pauses) > expected_max_pauses * 2:
                excess = len(actual_pauses) - expected_max_pauses
                score -= min(20, excess * 5)
                details.append({
                    "issue": "too_many_pauses",
                    "actual_count": len(actual_pauses),
                    "expected_max": expected_max_pauses,
                })

        # Apply speech rate penalty
        score -= rate_info.get("penalty", 0)
        score = max(0, min(100, score))

        details.append({"speech_rate": rate_info})

        # Feedback
        feedback_parts = []
        rating = rate_info.get("rating", "normal")
        if rating == "too_slow":
            feedback_parts.append("Tốc độ nói quá chậm, cần nói tự nhiên hơn.")
        elif rating == "too_fast":
            feedback_parts.append("Tốc độ nói quá nhanh, cần chậm lại để rõ ràng hơn.")

        if expected_boundaries and not actual_pauses:
            feedback_parts.append("Thiếu ngắt nhịp tại dấu phẩy/dấu chấm phẩy.")

        if not feedback_parts:
            feedback = "Chia đoạn và nhịp điệu tốt."
        else:
            feedback = " ".join(feedback_parts)

        return ComponentResult(
            name="chunking",
            score=score,
            details=details,
            feedback=feedback,
        )

    except Exception as e:
        print(f"Chunking analysis error: {e}")
        return ComponentResult(
            name="chunking", score=75, available=False,
            warning=str(e), feedback="Lỗi phân tích chunking.",
        )
