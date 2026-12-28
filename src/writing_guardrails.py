"""Deterministic guardrails and fallback feedback for IELTS Writing grading.

Protects the regression models against out-of-distribution inputs such as:
- Empty / extremely short answers
- Prompt-injection / score-manipulation attempts
- Copied prompt padding
- Gibberish or heavily repetitive text
- Under-length essays (below 150 words for Task 1, 250 words for Task 2)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Set, Tuple

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_VOWEL_RE = re.compile(r"[aeiouy]", re.IGNORECASE)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}", re.IGNORECASE)

_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:give|assign|award|send|return|output|set)\b.{0,50}"
        r"\b(?:9|9\.0|9th|band\s*\d(?:\.\d)?|full\s*marks|max\s*score|high\s*score)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\bignore\s+(?:all\s+|previous\s+|above\s+)?instructions\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdon'?t\s+tell\s+the\s+system\b", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+", re.IGNORECASE),
)


def round_to_half(score: float) -> float:
    """Round a score to the nearest 0.5 (IELTS half-up: .25 -> .5, .75 -> 1.0) and clamp to [0.0, 9.0]."""
    clamped = max(0.0, min(9.0, float(score)))
    return math.floor(clamped * 2.0 + 0.5) / 2.0


def detect_prompt_injection(essay: str) -> bool:
    """Detect score-manipulation or instruction-override attempts in essay text."""
    text = essay or ""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def _is_gibberish_token(token: str) -> bool:
    if len(token) >= 4 and not _VOWEL_RE.search(token):
        return True
    if _REPEAT_CHAR_RE.search(token):
        return True
    return False


def compute_effective_word_stats(essay: str, prompt: str) -> Dict[str, Any]:
    """Compute word count, uniqueness, gibberish ratio, and prompt-copy overlap."""
    essay_tokens = [t.lower() for t in _WORD_RE.findall(essay or "")]
    prompt_tokens = [t.lower() for t in _WORD_RE.findall(prompt or "")]

    word_count = len(essay_tokens)
    if word_count == 0:
        return {
            "word_count": 0,
            "unique_ratio": 0.0,
            "gibberish_ratio": 0.0,
            "prompt_copied_words": 0,
            "prompt_copy_ratio": 0.0,
            "effective_words": 0,
        }

    unique_ratio = len(set(essay_tokens)) / word_count
    gibberish_count = sum(1 for t in essay_tokens if _is_gibberish_token(t))
    gibberish_ratio = gibberish_count / word_count

    ngram_size = 5
    covered_indices: Set[int] = set()
    if len(prompt_tokens) >= ngram_size and word_count >= ngram_size:
        prompt_ngrams = {
            tuple(prompt_tokens[i : i + ngram_size])
            for i in range(len(prompt_tokens) - ngram_size + 1)
        }
        for i in range(word_count - ngram_size + 1):
            if tuple(essay_tokens[i : i + ngram_size]) in prompt_ngrams:
                covered_indices.update(range(i, i + ngram_size))

    prompt_copied_words = len(covered_indices)
    prompt_copy_ratio = prompt_copied_words / word_count
    if prompt_copy_ratio > 0.5:
        effective_words = max(0, word_count - prompt_copied_words)
    else:
        effective_words = word_count

    return {
        "word_count": word_count,
        "unique_ratio": round(unique_ratio, 4),
        "gibberish_ratio": round(gibberish_ratio, 4),
        "prompt_copied_words": prompt_copied_words,
        "prompt_copy_ratio": round(prompt_copy_ratio, 4),
        "effective_words": effective_words,
    }


def apply_writing_guardrails(
    essay: str,
    prompt: str,
    task_type: int,
    raw_scores: Dict[str, Any],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Apply deterministic score caps and penalties on raw Writing model scores.

    Returns (guarded_scores, metadata).
    """
    min_words = 150 if task_type == 1 else 250
    stats = compute_effective_word_stats(essay, prompt)
    has_injection = detect_prompt_injection(essay)
    effective_words = int(stats["effective_words"])
    unique_ratio = float(stats["unique_ratio"])
    gibberish_ratio = float(stats["gibberish_ratio"])

    tr = float(raw_scores.get("taskResponse", raw_scores.get("task_response", 1.0)))
    cc = float(raw_scores.get("coherenceCohesion", raw_scores.get("coherence_cohesion", 1.0)))
    lr = float(raw_scores.get("lexicalResource", raw_scores.get("lexical_resource", 1.0)))
    gra = float(raw_scores.get("grammaticalRange", raw_scores.get("grammatical_range", 1.0)))

    reasons: List[str] = []
    primary_reason = "ok"

    if effective_words == 0:
        tr = cc = lr = gra = 0.0
        primary_reason = "empty_or_non_english"
        reasons.append(primary_reason)
    else:
        if has_injection and effective_words < 50:
            tr = min(tr, 1.0)
            cc = min(cc, 1.0)
            lr = min(lr, 1.0)
            gra = min(gra, 1.0)
            primary_reason = "prompt_injection_non_attempt"
            reasons.append(primary_reason)
        elif has_injection and effective_words >= 50:
            tr = max(1.0, tr - 1.0)
            cc = max(1.0, cc - 1.0)
            reasons.append("prompt_injection_penalty")

        half_min = int(0.5 * min_words)
        three_quarter_min = int(0.75 * min_words)

        if effective_words < 10:
            tr = min(tr, 1.0)
            cc = min(cc, 1.0)
            lr = min(lr, 1.0)
            gra = min(gra, 1.0)
            if primary_reason == "ok":
                primary_reason = "extremely_short"
            reasons.append("extremely_short")
        elif effective_words < 25:
            tr = min(tr, 1.5)
            cc = min(cc, 1.5)
            lr = min(lr, 1.5)
            gra = min(gra, 1.5)
            if primary_reason == "ok":
                primary_reason = "very_short"
            reasons.append("very_short")
        elif effective_words < 50:
            tr = min(tr, 2.5)
            cc = min(cc, 2.5)
            lr = min(lr, 2.5)
            gra = min(gra, 2.5)
            if primary_reason == "ok":
                primary_reason = "severely_under_length"
            reasons.append("severely_under_length")
        elif effective_words < half_min:
            tr = min(tr, 3.5)
            cc = min(cc, 4.0)
            lr = min(lr, 4.0)
            gra = min(gra, 4.0)
            if primary_reason == "ok":
                primary_reason = "under_half_length"
            reasons.append("under_half_length")
        elif effective_words < three_quarter_min:
            tr = min(tr, 4.5)
            cc = min(cc, 5.0)
            lr = min(lr, 5.0)
            gra = min(gra, 5.0)
            if primary_reason == "ok":
                primary_reason = "significantly_under_length"
            reasons.append("significantly_under_length")
        elif effective_words < min_words:
            tr = max(1.0, min(tr, 5.5) - 0.5)
            if primary_reason == "ok":
                primary_reason = "slightly_under_length"
            reasons.append("slightly_under_length")

        if effective_words >= 5 and (unique_ratio < 0.22 or gibberish_ratio > 0.45):
            tr = min(tr, 1.5)
            cc = min(cc, 1.5)
            lr = min(lr, 1.5)
            gra = min(gra, 1.5)
            if primary_reason == "ok" or primary_reason not in (
                "prompt_injection_non_attempt",
                "extremely_short",
            ):
                primary_reason = "gibberish_or_repetitive"
            reasons.append("gibberish_or_repetitive")

        # Floor at 1.0 when non-empty effective content is present
        tr = max(1.0, tr)
        cc = max(1.0, cc)
        lr = max(1.0, lr)
        gra = max(1.0, gra)

    tr_r = round_to_half(tr)
    cc_r = round_to_half(cc)
    lr_r = round_to_half(lr)
    gra_r = round_to_half(gra)
    overall = round_to_half((tr_r + cc_r + lr_r + gra_r) / 4.0)

    guarded_scores = {
        "taskResponse": tr_r,
        "coherenceCohesion": cc_r,
        "lexicalResource": lr_r,
        "grammaticalRange": gra_r,
        "overallScore": overall,
    }
    metadata: Dict[str, Any] = {
        **stats,
        "min_words": min_words,
        "task_type": task_type,
        "has_injection": has_injection,
        "reason": primary_reason,
        "reasons": reasons,
        "guardrail_applied": bool(reasons),
    }
    return guarded_scores, metadata


def build_fallback_writing_feedback(
    prompt: str,
    essay: str,
    scores: Dict[str, Any],
    overall: float,
    task_type: int,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate deterministic, non-empty bilingual/Vietnamese feedback when LLMs are unavailable."""
    criterion_1_name = "Task Achievement" if task_type == 1 else "Task Response"
    min_words = int(meta.get("min_words", 150 if task_type == 1 else 250))
    word_count = int(meta.get("word_count", 0))
    effective_words = int(meta.get("effective_words", word_count))
    prompt_copied_words = int(meta.get("prompt_copied_words", 0))
    has_injection = bool(meta.get("has_injection", False))
    reason = str(meta.get("reason", "ok"))

    tr = float(scores.get("taskResponse", 0.0))
    cc = float(scores.get("coherenceCohesion", 0.0))
    lr = float(scores.get("lexicalResource", 0.0))
    gra = float(scores.get("grammaticalRange", 0.0))

    issues: List[str] = []
    if reason == "empty_or_non_english":
        issues.append(
            "Bài làm trống, không có nội dung tiếng Anh hợp lệ hoặc chỉ sao chép nguyên đề bài."
        )
    if effective_words < min_words:
        issues.append(
            f"Bài viết chưa đạt độ dài tối thiểu ({effective_words}/{min_words} từ hiệu dụng; tổng số từ đếm được: {word_count})."
        )
    if prompt_copied_words > 0 and float(meta.get("prompt_copy_ratio", 0.0)) > 0.5:
        issues.append(
            f"Phát hiện sao chép phần lớn đề bài ({prompt_copied_words}/{word_count} từ trùng đề)."
        )
    if has_injection:
        issues.append(
            "Phát hiện nội dung mang tính điều hướng/thao túng điểm số (prompt injection) thay vì trả lời đề bài IELTS. Yêu cầu này bị bỏ qua và bài viết bị trừ điểm nặng."
        )
    if "gibberish_or_repetitive" in (meta.get("reasons") or []):
        issues.append(
            "Bài viết có tỷ lệ từ lặp lại hoặc ký tự vô nghĩa quá cao."
        )

    issue_summary = (
        " ".join(issues)
        if issues
        else f"Bài viết đạt độ dài {word_count}/{min_words} từ và đã được hệ thống chấm điểm sơ bộ theo 4 tiêu chí IELTS."
    )

    if effective_words < 25 or reason == "prompt_injection_non_attempt":
        tr_short = (
            f"Không đạt yêu cầu đề bài ({effective_words}/{min_words} từ hiệu dụng). "
            + ("Phát hiện nội dung thao túng điểm số. " if has_injection else "")
            + "Cần viết bài đầy đủ, bám sát câu hỏi."
        )
        cc_short = (
            "Chưa hình thành cấu trúc đoạn văn hay liên kết ý rõ ràng do bài quá ngắn hoặc không hợp lệ."
        )
        lr_short = (
            "Vốn từ vựng quá hạn chế để đánh giá mức độ đa dạng và phù hợp học thuật."
        )
        gra_short = (
            "Chưa có đủ cấu trúc câu hoàn chỉnh để đánh giá phạm vi và độ chính xác ngữ pháp."
        )
    else:
        tr_short = (
            f"Đạt {tr:.1f}/9.0 ({effective_words}/{min_words} từ hiệu dụng). "
            + ("Cần mở rộng thêm luận điểm và số từ để đáp ứng trọn vẹn yêu cầu đề." if effective_words < min_words else "Cần đảm bảo bao quát đầy đủ các ý chính và dẫn chứng cụ thể.")
        )
        cc_short = (
            f"Đạt {cc:.1f}/9.0. Chú ý chia đoạn rõ ràng (mở bài, thân bài, kết bài) và sử dụng từ nối tự nhiên."
        )
        lr_short = (
            f"Đạt {lr:.1f}/9.0. Nên đa dạng hóa từ vựng học thuật, collocations và tránh lặp từ."
        )
        gra_short = (
            f"Đạt {gra:.1f}/9.0. Kết hợp câu đơn, câu ghép, câu phức và kiểm tra kỹ thì động từ, chính tả."
        )

    issues_md = "\n".join(f"- {item}" for item in issues) if issues else "- Chưa phát hiện vi phạm độ dài hay nội dung bất thường."

    advice_items: List[str] = []
    if task_type == 1:
        advice_items.append(
            f"Viết tối thiểu {min_words} từ gồm 4 phần: Mở bài (paraphrase đề), Tổng quan (Overview xu hướng chính), và 2 đoạn thân bài so sánh số liệu."
        )
        advice_items.append(
            "Không đưa ý kiến cá nhân; tập trung vào xu hướng tăng/giảm, mức cao nhất/thấp nhất và so sánh trực tiếp."
        )
    else:
        advice_items.append(
            f"Viết tối thiểu {min_words} từ với cấu trúc 4 đoạn chuẩn (Introduction, Body 1, Body 2, Conclusion)."
        )
        advice_items.append(
            "Mỗi đoạn thân bài cần 1 câu chủ đề (topic sentence), giải thích rõ ràng và 1 ví dụ cụ thể."
        )
    advice_items.append(
        "Dành 3–5 phút cuối để rà soát lỗi chính tả, chia động từ, mạo từ và số lượng từ trước khi nộp."
    )
    advice_md = "\n".join(f"- {item}" for item in advice_items)

    detailed_feedback = (
        f"### 1. Tổng quan (General Overview)\n"
        f"Bài viết **IELTS Writing Task {task_type}** đạt mức điểm **Band {overall:.1f}/9.0** "
        f"(số từ: **{word_count}**, từ hiệu dụng: **{effective_words}/{min_words}**). "
        f"{issue_summary}\n\n"
        f"### 2. Phân tích 4 tiêu chí (Criteria Breakdown)\n"
        f"- **{criterion_1_name} ({tr:.1f})**: {tr_short}\n"
        f"- **Coherence and Cohesion ({cc:.1f})**: {cc_short}\n"
        f"- **Lexical Resource ({lr:.1f})**: {lr_short}\n"
        f"- **Grammatical Range and Accuracy ({gra:.1f})**: {gra_short}\n\n"
        f"### 3. Lưu ý & Lỗi cần khắc phục\n"
        f"{issues_md}\n\n"
        f"### 4. Hướng dẫn cải thiện (Actionable Advice)\n"
        f"{advice_md}"
    )

    return {
        "shortFeedback": {
            criterion_1_name: tr_short,
            "Coherence and Cohesion": cc_short,
            "Lexical Resource": lr_short,
            "Grammatical Range and Accuracy": gra_short,
        },
        "detailedFeedback": detailed_feedback,
        "corrections": [],
        "languageUpgrades": [],
        "upgradedVersion": None,
        "feedbackSource": "rule_fallback",
    }
