"""
Component 3: Sentence Stress (Trọng âm câu) — Weight 15%
Refactored từ pronunciation.py analyze_sentence_stress().
Chỉ áp dụng cho target_type="sentence".
"""

import numpy as np
from typing import Optional
from . import ComponentResult
from .word_stress import _extract_pitch_contour, _mean_f0_in_window

try:
    from src.pronunciation import (
        tokenize_ipa,
        _extract_f0_peaks,
        _PARSELMOUTH_AVAILABLE,
    )
except ImportError:
    from pronunciation import (
        tokenize_ipa,
        _extract_f0_peaks,
        _PARSELMOUTH_AVAILABLE,
    )


def _get_expected_stress_positions(expected_ipa: str) -> list[int]:
    """Vị trí phoneme có stress mark (ˈ/ˌ) trong expected IPA."""
    tokens = tokenize_ipa(expected_ipa)
    stressed: list[int] = []
    phoneme_idx = 0
    for tok in tokens:
        if tok in ("ˈ", "ˌ"):
            stressed.append(phoneme_idx)
        else:
            phoneme_idx += 1
    return stressed


def _analyze_with_ctc_timestamps(
    audio_path: str,
    word_timestamps: list[dict],
) -> Optional[ComponentResult]:
    """Phân tích trọng âm câu trực tiếp từ syllable timestamps của CTC Forced Alignment."""
    flat_syls: list[dict] = []
    for wt in word_timestamps:
        w_idx = wt.get("word_idx", 0)
        for syl in wt.get("syllables", []):
            flat_syls.append({
                "word_idx": w_idx,
                "word_ipa": wt.get("word_ipa", ""),
                "syllable_idx": syl.get("syllable_idx", 0),
                "start_sec": float(syl["start_sec"]),
                "end_sec": float(syl["end_sec"]),
                "is_primary_stress": bool(syl.get("is_primary_stress")),
                "is_secondary_stress": bool(syl.get("is_secondary_stress")),
            })

    if not flat_syls:
        return None

    stressed_indices = [
        idx for idx, s in enumerate(flat_syls)
        if s["is_primary_stress"] or s["is_secondary_stress"]
    ]
    if not stressed_indices:
        return ComponentResult(
            name="sentence_stress", score=100,
            feedback="Không có stress marks trong expected IPA.",
        )

    frame_times, f0_values = _extract_pitch_contour(audio_path)
    if frame_times.size == 0 or not np.any(f0_values > 0):
        return None

    syl_f0 = [
        _mean_f0_in_window(frame_times, f0_values, s["start_sec"], s["end_sec"])
        for s in flat_syls
    ]
    voiced_syls = [v for v in syl_f0 if v > 0]
    if not voiced_syls:
        return ComponentResult(
            name="sentence_stress", score=50,
            warning="Không phát hiện voiced segments.",
            feedback="Không đủ voiced segments.",
        )

    f0_max, f0_min = max(voiced_syls), min(voiced_syls)
    f0_range = f0_max - f0_min if f0_max > f0_min else 1.0
    f0_norm = [((v - f0_min) / f0_range) if v > 0 else 0.0 for v in syl_f0]

    n_syllables = len(flat_syls)
    details = []
    matched = 0
    stress_midpoints: list[float] = []

    for syl_idx in stressed_indices:
        s = flat_syls[syl_idx]
        f0_at = f0_norm[syl_idx]
        THRESHOLD = 0.4
        is_high = f0_at >= THRESHOLD
        neighbors = [
            f0_norm[max(0, syl_idx - 1)],
            f0_norm[min(n_syllables - 1, syl_idx + 1)],
        ]
        is_peak = f0_at >= max(neighbors) * 0.85
        correct = is_high or is_peak
        if correct:
            matched += 1

        stress_midpoints.append((s["start_sec"] + s["end_sec"]) / 2.0)
        details.append({
            "word_idx": s["word_idx"],
            "syllable_group_idx": syl_idx,
            "start_sec": s["start_sec"],
            "end_sec": s["end_sec"],
            "f0_normalized": round(f0_at, 3),
            "is_correctly_stressed": correct,
            "alignment_method": "ctc_forced_alignment",
        })

    rhythm_penalty = 0
    if len(stress_midpoints) >= 3:
        intervals = np.diff(stress_midpoints)
        mean_int = float(np.mean(intervals))
        if mean_int > 0:
            cv = float(np.std(intervals)) / mean_int
            if cv > 0.5:
                rhythm_penalty = min(15, int(cv * 20))

    total = len(stressed_indices)
    accuracy = matched / total if total > 0 else 1.0
    score = max(0, int(50 + accuracy * 50) - rhythm_penalty)

    wrong = [d for d in details if not d["is_correctly_stressed"]]
    if not wrong and rhythm_penalty == 0:
        feedback = "Trọng âm câu tốt, nhịp điệu đều."
    elif wrong:
        feedback = (
            f"Phát hiện {len(wrong)}/{total} vị trí trọng âm câu chưa đúng. "
            "Hãy nhấn mạnh hơn vào từ quan trọng."
        )
    else:
        feedback = "Trọng âm câu đúng nhưng nhịp điệu chưa đều."

    return ComponentResult(
        name="sentence_stress",
        score=score,
        details=details,
        feedback=feedback,
    )


def analyze(
    audio_path: str,
    expected_ipa: str,
    target_type: str = "sentence",
    word_timestamps: Optional[list[dict]] = None,
) -> ComponentResult:
    """
    Phân tích trọng âm câu bằng F0 peak mapping.
    Ưu tiên CTC Forced Alignment timestamps; fallback sang voiced-gap proportional.
    Chỉ có nghĩa với target_type="sentence".
    """
    if target_type != "sentence":
        return ComponentResult(
            name="sentence_stress", score=100, available=False,
            warning="Chỉ áp dụng cho câu.",
            feedback="",
        )

    if not _PARSELMOUTH_AVAILABLE:
        return ComponentResult(
            name="sentence_stress", score=100, available=False,
            warning="praat-parselmouth chưa được cài.",
            feedback="Không thể phân tích trọng âm câu.",
        )

    try:
        if word_timestamps:
            ctc_res = _analyze_with_ctc_timestamps(audio_path, word_timestamps)
            if ctc_res is not None:
                return ctc_res

        f0_frames = _extract_f0_peaks(audio_path)
        if not f0_frames:
            return ComponentResult(
                name="sentence_stress", score=50, available=False,
                warning="Không trích xuất được F0.",
                feedback="Không đủ dữ liệu F0 để phân tích trọng âm câu.",
            )

        # Voiced frames
        voiced = [(i, v) for i, v in enumerate(f0_frames) if v > 0]
        if not voiced:
            return ComponentResult(
                name="sentence_stress", score=50,
                warning="Không phát hiện voiced segments.",
                feedback="Không đủ voiced segments.",
            )

        # Syllable-like groups (voiced segments separated by gaps ≥ 60ms)
        GAP_THRESHOLD = 3  # frames (~60ms)
        groups: list[list[tuple[int, float]]] = []
        current: list[tuple[int, float]] = []
        prev_idx = -99

        for idx, val in voiced:
            if current and idx - prev_idx > GAP_THRESHOLD:
                groups.append(current)
                current = []
            current.append((idx, val))
            prev_idx = idx
        if current:
            groups.append(current)

        if not groups:
            return ComponentResult(
                name="sentence_stress", score=50,
                feedback="Không đủ voiced segments.",
            )

        # F0 mean per group
        syl_f0 = [float(np.mean([v for _, v in g])) for g in groups]
        f0_max, f0_min = max(syl_f0), min(syl_f0)
        f0_range = f0_max - f0_min if f0_max > f0_min else 1.0
        f0_norm = [(v - f0_min) / f0_range for v in syl_f0]

        # Expected stress positions
        expected_stress_idx = _get_expected_stress_positions(expected_ipa)
        n_syllables = len(groups)

        if not expected_stress_idx:
            return ComponentResult(
                name="sentence_stress", score=100,
                feedback="Không có stress marks trong expected IPA.",
            )

        n_expected_phonemes = max(expected_stress_idx) + 1
        details = []
        matched = 0

        for pos in expected_stress_idx:
            ratio = pos / max(n_expected_phonemes - 1, 1)
            syl_idx = min(int(ratio * n_syllables), n_syllables - 1)
            f0_at = f0_norm[syl_idx]

            THRESHOLD = 0.4
            is_high = f0_at >= THRESHOLD
            neighbors = [
                f0_norm[max(0, syl_idx - 1)],
                f0_norm[min(n_syllables - 1, syl_idx + 1)],
            ]
            is_peak = f0_at >= max(neighbors) * 0.85

            correct = is_high or is_peak
            if correct:
                matched += 1

            details.append({
                "expected_phoneme_idx": pos,
                "syllable_group_idx": syl_idx,
                "f0_normalized": round(f0_at, 3),
                "is_correctly_stressed": correct,
                "alignment_method": "voiced_gap_fallback",
            })

        # Rhythm check: variance of intervals between stress peaks
        stress_frame_positions = []
        for d in details:
            g_idx = d["syllable_group_idx"]
            if g_idx < len(groups):
                avg_frame = np.mean([idx for idx, _ in groups[g_idx]])
                stress_frame_positions.append(avg_frame)

        rhythm_penalty = 0
        if len(stress_frame_positions) >= 3:
            intervals = np.diff(stress_frame_positions)
            cv = np.std(intervals) / max(np.mean(intervals), 1)
            if cv > 0.5:
                rhythm_penalty = min(15, int(cv * 20))

        total = len(expected_stress_idx)
        accuracy = matched / total if total > 0 else 1.0
        score = max(0, int(50 + accuracy * 50) - rhythm_penalty)

        wrong = [d for d in details if not d["is_correctly_stressed"]]
        if not wrong and rhythm_penalty == 0:
            feedback = "Trọng âm câu tốt, nhịp điệu đều."
        elif wrong:
            feedback = (
                f"Phát hiện {len(wrong)}/{total} vị trí trọng âm câu chưa đúng. "
                "Hãy nhấn mạnh hơn vào từ quan trọng."
            )
        else:
            feedback = "Trọng âm câu đúng nhưng nhịp điệu chưa đều."

        return ComponentResult(
            name="sentence_stress",
            score=score,
            details=details,
            feedback=feedback,
        )

    except Exception as e:
        print(f"Sentence stress analysis error: {e}")
        return ComponentResult(
            name="sentence_stress", score=50, available=False,
            warning=str(e), feedback="Lỗi phân tích trọng âm câu.",
        )
