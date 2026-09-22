"""
Component 2: Word Stress (Trọng âm từ) — Weight 20%
Dùng Parselmouth F0 per-syllable + eSpeak stress positions.
Librosa energy-based word boundary detection.
"""

import numpy as np
from typing import Optional
from . import ComponentResult

try:
    from src.pronunciation import (
        tokenize_ipa,
        get_expected_ipa,
    )
except ImportError:
    from pronunciation import (
        tokenize_ipa,
        get_expected_ipa,
    )

# Lazy import heavy deps
_parselmouth = None
_librosa = None


def _get_parselmouth():
    global _parselmouth
    if _parselmouth is None:
        try:
            import parselmouth
            _parselmouth = parselmouth
        except ImportError:
            pass
    return _parselmouth


def _get_librosa():
    global _librosa
    if _librosa is None:
        try:
            import librosa
            _librosa = librosa
        except ImportError:
            pass
    return _librosa


def _split_ipa_into_words(ipa_string: str) -> list[str]:
    """Tách IPA string thành list IPA cho từng từ (split bằng space)."""
    if not ipa_string or ipa_string in ("N/A", "Error"):
        return []
    return [w.strip() for w in ipa_string.split() if w.strip()]


def _count_syllables_ipa(word_ipa: str) -> int:
    """Đếm syllable trong 1 từ IPA bằng cách đếm vowel nuclei."""
    tokens = tokenize_ipa(word_ipa)
    VOWELS = {
        "iː", "ɪ", "eɪ", "ɛ", "e", "æ", "ɑː", "ɑ", "ɒ", "ɔː", "ɔ",
        "oʊ", "ɔɪ", "ʊ", "uː", "aɪ", "aʊ", "ə", "ɜː", "ɜ", "ʌ",
        "ɪə", "eə", "ʊə", "i", "u", "a", "o",
    }
    count = sum(1 for t in tokens if t in VOWELS)
    return max(count, 1)


def _get_stressed_syllable_index(word_ipa: str) -> Optional[int]:
    """
    Trả về index (0-based) của syllable có primary stress (ˈ).
    None nếu không có stress mark.
    """
    tokens = tokenize_ipa(word_ipa)
    VOWELS = {
        "iː", "ɪ", "eɪ", "ɛ", "e", "æ", "ɑː", "ɑ", "ɒ", "ɔː", "ɔ",
        "oʊ", "ɔɪ", "ʊ", "uː", "aɪ", "aʊ", "ə", "ɜː", "ɜ", "ʌ",
        "ɪə", "eə", "ʊə", "i", "u", "a", "o",
    }
    syllable_idx = -1
    stress_at_next_vowel = False
    for tok in tokens:
        if tok == "ˈ":
            stress_at_next_vowel = True
        elif tok in VOWELS:
            syllable_idx += 1
            if stress_at_next_vowel:
                return syllable_idx
            stress_at_next_vowel = False
        elif tok == "ˌ":
            pass  # Secondary stress — skip cho giờ
    return None


def _detect_word_boundaries(audio_path: str, n_words: int) -> list[tuple[float, float]]:
    """
    Detect word boundaries từ audio dùng librosa energy/onset.
    Trả về list (start_sec, end_sec) cho mỗi word.
    """
    librosa = _get_librosa()
    if librosa is None:
        return []

    try:
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)

        if n_words <= 1:
            return [(0.0, duration)]

        # RMS energy envelope
        frame_length = 2048
        hop_length = 512
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        times = librosa.frames_to_time(
            np.arange(len(rms)), sr=sr, hop_length=hop_length
        )

        # Onset detection — tìm điểm bắt đầu năng lượng tăng đột biến
        onset_frames = librosa.onset.onset_detect(
            y=y, sr=sr, hop_length=hop_length,
            backtrack=True, units="frames",
        )
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)

        # Nếu số onset < n_words, fallback proportional
        if len(onset_times) < n_words - 1:
            boundaries = []
            segment = duration / n_words
            for i in range(n_words):
                boundaries.append((segment * i, segment * (i + 1)))
            return boundaries

        # Chọn top (n_words - 1) onset mạnh nhất làm word boundaries
        # Ưu tiên onset có khoảng cách đều
        if len(onset_times) >= n_words - 1:
            # Lấy n_words-1 onset phân bố đều nhất
            target_positions = [duration * (i + 1) / n_words for i in range(n_words - 1)]
            selected = []
            used = set()
            for target in target_positions:
                diffs = [(abs(ot - target), j) for j, ot in enumerate(onset_times) if j not in used]
                if diffs:
                    _, best_idx = min(diffs)
                    selected.append(onset_times[best_idx])
                    used.add(best_idx)
            selected.sort()

            boundaries = []
            prev = 0.0
            for s in selected:
                boundaries.append((prev, s))
                prev = s
            boundaries.append((prev, duration))
            return boundaries

        return [(0.0, duration)]

    except Exception as e:
        print(f"Word boundary detection error: {e}")
        # Fallback: proportional split
        try:
            y, sr = librosa.load(audio_path, sr=16000)
            duration = librosa.get_duration(y=y, sr=sr)
            seg = duration / n_words
            return [(seg * i, seg * (i + 1)) for i in range(n_words)]
        except Exception:
            return []


def _get_f0_in_range(audio_path: str, start_sec: float, end_sec: float) -> list[float]:
    """Trích xuất F0 frames trong khoảng [start, end] giây."""
    pm = _get_parselmouth()
    if pm is None:
        return []
    try:
        from parselmouth.praat import call as praat_call
        sound = pm.Sound(audio_path)
        # Extract đoạn cần thiết
        segment = praat_call(sound, "Extract part", start_sec, end_sec, "rectangular", 1.0, "no")
        pitch = praat_call(segment, "To Pitch", 0.0, 75.0, 600.0)
        n_frames = int(praat_call(pitch, "Get number of frames"))
        f0s = []
        for i in range(1, n_frames + 1):
            v = praat_call(pitch, "Get value in frame", i, "Hertz")
            f0s.append(float(v) if v == v else 0.0)
        return f0s
    except Exception as e:
        print(f"F0 extraction error: {e}")
        return []


def analyze(
    audio_path: str,
    target_text: str,
    expected_ipa: str,
    target_type: str = "word",
) -> ComponentResult:
    """
    Phân tích trọng âm từ.
    - Từ đơn: kiểm tra primary stress syllable có F0 peak
    - Câu: kiểm tra từng từ trong câu
    """
    pm = _get_parselmouth()
    if pm is None:
        return ComponentResult(
            name="word_stress", score=100, available=False,
            warning="praat-parselmouth chưa được cài.",
            feedback="Không thể phân tích trọng âm từ (thiếu Parselmouth).",
        )

    words = target_text.strip().split()
    word_ipas = _split_ipa_into_words(expected_ipa)

    # Nếu chỉ 1 từ và ≤ 1 syllable → auto pass
    if len(words) <= 1:
        if word_ipas:
            n_syl = _count_syllables_ipa(word_ipas[0])
            if n_syl <= 1:
                return ComponentResult(
                    name="word_stress", score=100,
                    feedback="Từ đơn 1 âm tiết — không cần kiểm tra trọng âm.",
                )

    # Detect word boundaries
    word_bounds = _detect_word_boundaries(audio_path, len(words))
    if not word_bounds:
        return ComponentResult(
            name="word_stress", score=75, available=False,
            warning="Không detect được word boundaries từ audio.",
            feedback="Không thể chia ranh giới từ trong audio.",
        )

    # Phân tích từng word
    details = []
    correct_count = 0
    total_checked = 0

    for i, word in enumerate(words):
        if i >= len(word_ipas) or i >= len(word_bounds):
            break

        w_ipa = word_ipas[i]
        n_syl = _count_syllables_ipa(w_ipa)

        if n_syl <= 1:
            # 1 syllable → auto correct (không có stress distinction)
            details.append({
                "word": word,
                "word_ipa": w_ipa,
                "syllable_count": n_syl,
                "expected_stress_syllable": None,
                "is_correct": True,
                "reason": "monosyllabic",
            })
            correct_count += 1
            total_checked += 1
            continue

        expected_stress_syl = _get_stressed_syllable_index(w_ipa)
        if expected_stress_syl is None:
            # Không có stress mark trong IPA → skip
            details.append({
                "word": word,
                "word_ipa": w_ipa,
                "syllable_count": n_syl,
                "expected_stress_syllable": None,
                "is_correct": True,
                "reason": "no_stress_mark",
            })
            correct_count += 1
            total_checked += 1
            continue

        # Lấy F0 trong word boundary
        start, end = word_bounds[i]
        f0_frames = _get_f0_in_range(audio_path, start, end)

        if not f0_frames or all(v == 0 for v in f0_frames):
            details.append({
                "word": word,
                "word_ipa": w_ipa,
                "syllable_count": n_syl,
                "expected_stress_syllable": expected_stress_syl,
                "is_correct": True,
                "reason": "no_voiced_data",
            })
            correct_count += 1
            total_checked += 1
            continue

        # Chia F0 frames thành n_syl syllable segments (proportional)
        voiced = [v for v in f0_frames if v > 0]
        if not voiced:
            details.append({
                "word": word, "word_ipa": w_ipa,
                "syllable_count": n_syl, "expected_stress_syllable": expected_stress_syl,
                "is_correct": True, "reason": "no_voiced_data",
            })
            correct_count += 1
            total_checked += 1
            continue

        frames_per_syl = max(1, len(f0_frames) // n_syl)
        syl_f0_means = []
        for s in range(n_syl):
            start_frame = s * frames_per_syl
            end_frame = start_frame + frames_per_syl if s < n_syl - 1 else len(f0_frames)
            chunk = f0_frames[start_frame:end_frame]
            voiced_chunk = [v for v in chunk if v > 0]
            syl_f0_means.append(np.mean(voiced_chunk) if voiced_chunk else 0.0)

        # Syllable với F0 cao nhất = stressed syllable (actual)
        if syl_f0_means:
            actual_stress_syl = int(np.argmax(syl_f0_means))
            is_correct = actual_stress_syl == expected_stress_syl

            # Tolerant: nếu difference < 15% thì vẫn coi là đúng
            if not is_correct and max(syl_f0_means) > 0:
                expected_f0 = syl_f0_means[expected_stress_syl]
                max_f0 = max(syl_f0_means)
                if expected_f0 / max_f0 > 0.85:
                    is_correct = True
        else:
            actual_stress_syl = None
            is_correct = True

        if is_correct:
            correct_count += 1

        total_checked += 1
        details.append({
            "word": word,
            "word_ipa": w_ipa,
            "syllable_count": n_syl,
            "expected_stress_syllable": expected_stress_syl,
            "actual_stress_syllable": actual_stress_syl,
            "syllable_f0_means": [round(v, 1) for v in syl_f0_means],
            "is_correct": is_correct,
        })

    # Score
    if total_checked == 0:
        score = 100
    else:
        score = int((correct_count / total_checked) * 100)

    # Feedback
    wrong = [d for d in details if not d.get("is_correct", True)]
    if not wrong:
        feedback = "Trọng âm từ chính xác."
    else:
        parts = []
        for d in wrong[:3]:
            w = d.get("word", "")
            exp = d.get("expected_stress_syllable", "?")
            parts.append(f"'{w}' — cần nhấn âm tiết {exp + 1}")
        feedback = "Sai trọng âm: " + "; ".join(parts) + "."

    return ComponentResult(
        name="word_stress",
        score=score,
        details=details,
        feedback=feedback,
    )
