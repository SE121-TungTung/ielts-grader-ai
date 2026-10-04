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
        grade_pronunciation_advanced,
        get_expected_ipa,
    )
except ImportError:
    from pronunciation import (
        grade_pronunciation_advanced,
        get_expected_ipa,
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


def _get_weights(target_type: str) -> dict[str, float]:
    """Lấy bộ trọng số phù hợp với target_type."""
    if target_type == "word":
        return WEIGHTS_WORD
    elif target_type == "phrase":
        return WEIGHTS_PHRASE
    else:  # sentence, ipa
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
    # 1. IPA extraction
    ipa_data = grade_pronunciation_advanced(audio_path, target_text, accent=accent)
    actual_ipa = ipa_data.get("actual_ipa", "N/A")
    expected_ipa = ipa_data.get("expected_ipa", "N/A")

    # 2. Run all 7 components
    components: dict[str, ComponentResult] = {}

    # C1: Individual Sounds (luôn chạy)
    components["individual_sounds"] = individual_sounds.analyze(
        actual_ipa=actual_ipa,
        expected_ipa=expected_ipa,
    )

    # C2: Word Stress (luôn chạy)
    components["word_stress"] = word_stress.analyze(
        audio_path=audio_path,
        target_text=target_text,
        expected_ipa=expected_ipa,
        target_type=target_type,
    )

    # C3: Sentence Stress (chỉ sentence)
    components["sentence_stress"] = sentence_stress.analyze(
        audio_path=audio_path,
        expected_ipa=expected_ipa,
        target_type=target_type,
    )

    # C4: Linking (sentence/phrase)
    components["linking"] = linking.analyze(
        actual_ipa=actual_ipa,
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

    # C7: Contracted Words (luôn chạy)
    components["contracted_words"] = contracted_words.analyze(
        actual_ipa=actual_ipa,
        target_text=target_text,
        target_type=target_type,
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

    # 4. Aggregate feedback
    feedback_sections = []
    for name in [
        "individual_sounds", "word_stress", "sentence_stress",
        "linking", "intonation", "chunking", "contracted_words",
    ]:
        comp = components.get(name)
        if comp and comp.available and comp.feedback:
            label = _COMPONENT_LABELS.get(name, name)
            score_str = f"[{comp.score}/100]" if comp.score < 90 else "[Đạt]"
            feedback_sections.append(f"**{label}** {score_str}: {comp.feedback}")

    if not feedback_sections:
        feedback_text = "Tuyệt vời! Phát âm chính xác ở tất cả các thành phần."
    else:
        feedback_text = "\n".join(feedback_sections)

    return PronunciationScore(
        overall_score=overall_score,
        components=components,
        component_scores=component_scores,
        weights_used=weights,
        feedback_text=feedback_text,
        actual_ipa=actual_ipa,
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
