"""
Pronunciation Scorer — Weighted aggregation of all 7 components.
Trả về combined final score + component breakdown.
"""

from dataclasses import dataclass, field
from typing import Optional
from . import ComponentResult

# Import all 7 component modules
from . import (
    individual_sounds,
    word_stress,
    sentence_stress,
    linking,
    intonation,
    chunking,
    contracted_words,
)

try:
    from src.pronunciation import (
        build_aligned_actual_ipa,
        grade_pronunciation_advanced,
        get_expected_ipa,
        generate_rule_feedback,
    )
except ImportError:
    from pronunciation import (
        build_aligned_actual_ipa,
        grade_pronunciation_advanced,
        get_expected_ipa,
        generate_rule_feedback,
    )


# ============================================================
# WEIGHTS — Phân bổ theo target_type
# ============================================================

WEIGHTS_SENTENCE = {
    "individual_sounds":  0.30,
    "word_stress":        0.20,
    "sentence_stress":    0.15,
    "linking":            0.15,
    "intonation":        0.10,
    "chunking":          0.05,
    "contracted_words":  0.05,
}

WEIGHTS_WORD = {
    "individual_sounds":  0.60,
    "word_stress":        0.35,
    "contracted_words":  0.05,
}

WEIGHTS_PHRASE = {
    "individual_sounds":  0.35,
    "word_stress":        0.20,
    "linking":            0.25,
    "intonation":        0.10,
    "contracted_words":  0.10,
}

WEIGHTS_IPA = {
    "individual_sounds":  1.0,
}

WRONG_WORD_GUARD_THRESHOLD = 50
WRONG_WORD_GUARD_MARGIN = 10


def _get_weights(target_type: str) -> dict[str, float]:
    """Lấy bộ trọng số phù hợp với target_type."""
    if target_type == "word":
        return WEIGHTS_WORD
    elif target_type == "phrase":
        return WEIGHTS_PHRASE
    elif target_type == "ipa":
        return WEIGHTS_IPA
    else:  # sentence, paragraph
        return WEIGHTS_SENTENCE


@dataclass
class PronunciationScore:
    """Kết quả tổng hợp của toàn bộ 7-component assessment."""
    overall_score: int              # 0–100 weighted final score
    components: dict[str, ComponentResult] = field(default_factory=dict)
    component_scores: dict[str, Optional[int]] = field(default_factory=dict)
    weights_used: dict[str, float] = field(default_factory=dict)
    feedback_text: str = ""
    target_type: str = "word"
    actual_ipa: str = "N/A"
    expected_ipa: str = "N/A"


def run_full_assessment(
    audio_path: str,
    target_text: str,
    target_type: str = "word",
    accent: str = "US",
) -> PronunciationScore:
    """
    Chạy đủ 7 components và tính weighted final score.

    Args:
        audio_path: Đường dẫn file audio (wav/mp3).
        target_text: Văn bản mục tiêu.
        target_type: "word" | "phrase" | "sentence" | "ipa"
        accent: "US" | "UK"

    Returns:
        PronunciationScore với overall_score, component breakdown, feedback.
    """
    # 1. IPA extraction + CTC forced alignment timestamps
    ipa_data = grade_pronunciation_advanced(
        audio_path,
        target_text,
        accent=accent,
        target_type=target_type,
    )
    actual_ipa = ipa_data.get("actual_ipa", "N/A")
    expected_ipa = ipa_data.get("expected_ipa", "N/A")
    word_timestamps = ipa_data.get("word_timestamps")
    phoneme_gop = ipa_data.get("phoneme_gop") or []

    # 2. Run all 7 components
    components: dict[str, ComponentResult] = {}

    # C1: Individual Sounds (luôn chạy)
    components["individual_sounds"] = individual_sounds.analyze(
        actual_ipa=actual_ipa,
        expected_ipa=expected_ipa,
        phoneme_gop=phoneme_gop,
    )
    c1_details_initial = components["individual_sounds"].details
    display_actual = (
        build_aligned_actual_ipa(c1_details_initial, expected_ipa) or actual_ipa
        if c1_details_initial and actual_ipa not in ("", "N/A", "Error")
        else actual_ipa
    )

    # C2: Word Stress (luôn chạy trừ ipa)
    components["word_stress"] = word_stress.analyze(
        audio_path=audio_path,
        target_text=target_text,
        expected_ipa=expected_ipa,
        target_type=target_type,
        word_timestamps=word_timestamps,
    )

    # C3: Sentence Stress (chỉ sentence)
    components["sentence_stress"] = sentence_stress.analyze(
        audio_path=audio_path,
        expected_ipa=expected_ipa,
        target_type=target_type,
        word_timestamps=word_timestamps,
    )

    # C4: Linking (sentence/phrase)
    components["linking"] = linking.analyze(
        actual_ipa=display_actual,
        expected_ipa=expected_ipa,
        target_text=target_text,
        target_type=target_type,
    )

    # C5: Intonation (sentence/phrase)
    components["intonation"] = intonation.analyze(
        audio_path=audio_path,
        target_text=target_text,
        target_type=target_type,
    )

    # C6: Chunking (sentence)
    components["chunking"] = chunking.analyze(
        audio_path=audio_path,
        target_text=target_text,
        target_type=target_type,
    )

    # C7: Contracted Words (luôn chạy trừ ipa)
    components["contracted_words"] = contracted_words.analyze(
        actual_ipa=display_actual,
        target_text=target_text,
        target_type=target_type,
        accent=accent,
    )

    # 3. Weighted final score
    weights = _get_weights(target_type)
    weighted_sum = 0.0
    total_weight = 0.0
    component_scores: dict[str, Optional[int]] = {}

    for name, w in weights.items():
        comp = components.get(name)
        if comp and comp.available:
            weighted_sum += comp.score * w
            total_weight += w
            component_scores[name] = comp.score
        else:
            component_scores[name] = None

    # Components không có trong weights → None
    for name in components:
        if name not in component_scores:
            component_scores[name] = components[name].score if components[name].available else None

    if total_weight > 0:
        overall_score = int(round(weighted_sum / total_weight))
    else:
        overall_score = 0

    overall_score = max(0, min(100, overall_score))

    # Wrong-word guard: khi phần lớn âm vị sai (đọc sai từ / câu), các tiêu chí phụ
    # (trọng âm, từ rút gọn, ngữ điệu...) không còn ý nghĩa và không được nâng điểm tổng.
    c1_guard = components.get("individual_sounds")
    if (
        target_type != "ipa"
        and c1_guard is not None
        and c1_guard.available
        and c1_guard.score < WRONG_WORD_GUARD_THRESHOLD
    ):
        overall_score = min(overall_score, c1_guard.score + WRONG_WORD_GUARD_MARGIN)

    # 4. Aggregate concise feedback
    failing: list[str] = []
    passed: list[str] = []
    for name in [
        "individual_sounds", "word_stress", "sentence_stress",
        "linking", "intonation", "chunking", "contracted_words",
    ]:
        comp = components.get(name)
        if not (comp and comp.available):
            continue
        label = _COMPONENT_LABELS.get(name, name)
        if comp.score >= 90:
            passed.append(label)
        elif comp.feedback:
            failing.append(f"**{label}** [{comp.score}/100]: {comp.feedback}")

    c1_comp = components.get("individual_sounds")
    c1_details = c1_comp.details if c1_comp else []
    tips = ""
    if c1_details and any(r.get("error_type", "correct") != "correct" for r in c1_details):
        error_summary: dict[str, int] = {}
        for r in c1_details:
            et = r.get("error_type", "correct")
            error_summary[et] = error_summary.get(et, 0) + 1
        tips = generate_rule_feedback(error_summary, c1_details)

    sections = list(failing)
    if passed:
        sections.append("**Đạt chuẩn**: " + ", ".join(passed) + ".")
    if tips:
        sections.append("**Mẹo khẩu hình**:\n" + tips)

    if not failing and not tips:
        feedback_text = "Tuyệt vời! Phát âm chính xác ở tất cả các thành phần."
    else:
        feedback_text = "\n".join(sections)

    return PronunciationScore(
        overall_score=overall_score,
        components=components,
        component_scores=component_scores,
        weights_used=weights,
        feedback_text=feedback_text,
        actual_ipa=display_actual,
        expected_ipa=expected_ipa,
        target_type=target_type,
    )


_COMPONENT_LABELS = {
    "individual_sounds": "Âm vị",
    "word_stress": "Trọng âm từ",
    "sentence_stress": "Trọng âm câu",
    "linking": "Nối âm",
    "intonation": "Ngữ điệu",
    "chunking": "Chia đoạn",
    "contracted_words": "Từ rút gọn",
}
