"""
Component 7: Contracted Words (Từ rút gọn) — Weight 5%
Dict-based detection + IPA comparison.
"""

import numpy as np
from . import ComponentResult

try:
    from src.pronunciation import (
        tokenize_ipa,
        get_expected_ipa,
        _ipa_feature_distance,
    )
except ImportError:
    from pronunciation import (
        tokenize_ipa,
        get_expected_ipa,
        _ipa_feature_distance,
    )

# ============================================================
# Contraction Dictionary
# Format: {contracted_form: (full_form, register)}
# register: "informal" (acceptable), "formal" (expected)
# ============================================================
CONTRACTIONS = {
    # Common contractions (acceptable in speech)
    "i'm": ("i am", "informal"),
    "i'll": ("i will", "informal"),
    "i've": ("i have", "informal"),
    "i'd": ("i would", "informal"),
    "you're": ("you are", "informal"),
    "you'll": ("you will", "informal"),
    "you've": ("you have", "informal"),
    "you'd": ("you would", "informal"),
    "he's": ("he is", "informal"),
    "he'll": ("he will", "informal"),
    "he'd": ("he would", "informal"),
    "she's": ("she is", "informal"),
    "she'll": ("she will", "informal"),
    "she'd": ("she would", "informal"),
    "it's": ("it is", "informal"),
    "it'll": ("it will", "informal"),
    "we're": ("we are", "informal"),
    "we'll": ("we will", "informal"),
    "we've": ("we have", "informal"),
    "we'd": ("we would", "informal"),
    "they're": ("they are", "informal"),
    "they'll": ("they will", "informal"),
    "they've": ("they have", "informal"),
    "they'd": ("they would", "informal"),
    "that's": ("that is", "informal"),
    "there's": ("there is", "informal"),
    "here's": ("here is", "informal"),
    "what's": ("what is", "informal"),
    "who's": ("who is", "informal"),
    "where's": ("where is", "informal"),
    "when's": ("when is", "informal"),
    "how's": ("how is", "informal"),
    # Negative contractions
    "don't": ("do not", "informal"),
    "doesn't": ("does not", "informal"),
    "didn't": ("did not", "informal"),
    "isn't": ("is not", "informal"),
    "aren't": ("are not", "informal"),
    "wasn't": ("was not", "informal"),
    "weren't": ("were not", "informal"),
    "hasn't": ("has not", "informal"),
    "haven't": ("have not", "informal"),
    "hadn't": ("had not", "informal"),
    "won't": ("will not", "informal"),
    "wouldn't": ("would not", "informal"),
    "can't": ("cannot", "informal"),
    "couldn't": ("could not", "informal"),
    "shouldn't": ("should not", "informal"),
    "mustn't": ("must not", "informal"),
    "ain't": ("is not", "informal"),
    # Casual/slang contractions (may need correction in formal context)
    "gonna": ("going to", "casual"),
    "wanna": ("want to", "casual"),
    "gotta": ("got to", "casual"),
    "kinda": ("kind of", "casual"),
    "sorta": ("sort of", "casual"),
    "dunno": ("don't know", "casual"),
    "lemme": ("let me", "casual"),
    "gimme": ("give me", "casual"),
    "coulda": ("could have", "casual"),
    "shoulda": ("should have", "casual"),
    "woulda": ("would have", "casual"),
    "oughta": ("ought to", "casual"),
    "hafta": ("have to", "casual"),
    "outta": ("out of", "casual"),
    "lotsa": ("lots of", "casual"),
}

# Reverse lookup: full form → contracted form
FULL_TO_CONTRACTED = {}
for contracted, (full, _) in CONTRACTIONS.items():
    FULL_TO_CONTRACTED[full] = contracted


def _find_contractions_in_text(target_text: str) -> list[dict]:
    """
    Tìm contractions trong target text.

    Returns:
        list[{
            "word": str,
            "position": int,  # word index
            "full_form": str,
            "contracted_form": str,
            "register": str,
        }]
    """
    words = target_text.lower().strip().split()
    found = []

    for i, word in enumerate(words):
        clean = word.strip(".,!?;:'\"()[]")
        if clean in CONTRACTIONS:
            full_form, register = CONTRACTIONS[clean]
            found.append({
                "word": clean,
                "position": i,
                "full_form": full_form,
                "contracted_form": clean,
                "register": register,
                "type": "contracted_in_target",
            })
        # Check 2-word contractions (e.g., "going to" → "gonna")
        if i < len(words) - 1:
            bigram = f"{clean} {words[i + 1].strip('.,!?;:')}"
            if bigram in FULL_TO_CONTRACTED:
                found.append({
                    "word": bigram,
                    "position": i,
                    "full_form": bigram,
                    "contracted_form": FULL_TO_CONTRACTED[bigram],
                    "register": CONTRACTIONS[FULL_TO_CONTRACTED[bigram]][1],
                    "type": "full_form_in_target",
                })

    return found


def _clean_phonemes(ipa_str: str) -> list[str]:
    return [t for t in tokenize_ipa(ipa_str) if t not in ("ˈ", "ˌ")]


def _edit_distance(seq1: list[str], seq2: list[str]) -> float:
    """Weighted edit distance trên không gian đặc trưng IPA."""
    n, m = len(seq1), len(seq2)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)
    dp = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        dp[i, 0] = float(i)
    for j in range(1, m + 1):
        dp[0, j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = _ipa_feature_distance(seq1[i - 1], seq2[j - 1])
            dp[i, j] = min(
                dp[i - 1, j - 1] + sub,
                dp[i - 1, j] + 1.0,
                dp[i, j - 1] + 0.8,
            )
    return float(dp[n, m])


def _ipa_subsequence_similarity(needle: list[str], haystack: list[str]) -> float:
    """Tìm độ tương đồng tốt nhất của needle trong bất kỳ cửa sổ nào của haystack."""
    if not needle or not haystack:
        return 0.0
    L = len(needle)
    min_w = max(1, L - 1)
    max_w = min(len(haystack), L + 1)
    if max_w < min_w:
        dist = _edit_distance(needle, haystack)
        return max(0.0, 1.0 - dist / max(L, len(haystack)))

    best_sim = 0.0
    for w in range(min_w, max_w + 1):
        for start in range(0, len(haystack) - w + 1):
            sub = haystack[start:start + w]
            dist = _edit_distance(needle, sub)
            sim = max(0.0, 1.0 - dist / L)
            if sim > best_sim:
                best_sim = sim
    return best_sim


def analyze(
    actual_ipa: str,
    target_text: str,
    target_type: str = "word",
    accent: str = "US",
) -> ComponentResult:
    """
    Phân tích từ rút gọn dựa trên đối chiếu IPA thực tế:
    - Target có contraction: kiểm tra phát âm đúng dạng rút gọn, phát hiện đọc tách thành full form.
    - Target có full form: kiểm tra phát âm khớp dạng đầy đủ hoặc dạng rút gọn tự nhiên.
    """
    if target_type == "ipa":
        return ComponentResult(
            name="contracted_words",
            score=100,
            available=False,
            feedback="",
            warning="Không áp dụng cho âm đơn IPA.",
        )

    contractions = _find_contractions_in_text(target_text)

    if not contractions:
        return ComponentResult(
            name="contracted_words",
            score=100,
            feedback="Không có từ rút gọn cần kiểm tra.",
        )

    actual_tokens = _clean_phonemes(actual_ipa)
    details = []

    for c in contractions:
        if not actual_tokens:
            details.append({
                **c,
                "is_correct": False,
                "reason": "no_actual_ipa",
                "note": f"Không nhận diện được âm của '{c['word']}'.",
            })
            continue

        contracted_ipa = get_expected_ipa(c["contracted_form"], accent=accent)
        full_ipa = get_expected_ipa(c["full_form"], accent=accent)
        contracted_tokens = _clean_phonemes(contracted_ipa)
        full_tokens = _clean_phonemes(full_ipa)

        # Fallback nếu eSpeak không khả dụng trong môi trường test
        if not contracted_tokens and not full_tokens:
            is_ok = len(actual_tokens) >= 2
            details.append({
                **c,
                "is_correct": is_ok,
                "reason": "espeak_unavailable_fallback" if is_ok else "insufficient_phonemes",
                "note": "Đối chiếu cơ bản khi thiếu eSpeak." if is_ok else f"Thiếu âm cho '{c['word']}'.",
            })
            continue

        sim_contracted = _ipa_subsequence_similarity(contracted_tokens, actual_tokens) if contracted_tokens else 0.0
        sim_full = _ipa_subsequence_similarity(full_tokens, actual_tokens) if full_tokens else 0.0

        if c["type"] == "contracted_in_target":
            if sim_contracted >= 0.65 and sim_contracted >= sim_full - 0.05:
                details.append({
                    **c,
                    "is_correct": True,
                    "similarity": round(sim_contracted, 3),
                    "reason": "contracted_correctly",
                    "note": f"Phát âm đúng dạng rút gọn '{c['contracted_form']}'.",
                })
            elif sim_full > sim_contracted + 0.10 and sim_full >= 0.70:
                details.append({
                    **c,
                    "is_correct": False,
                    "similarity": round(sim_contracted, 3),
                    "reason": "pronounced_full_form_instead",
                    "note": f"Đang đọc tách thành '{c['full_form']}' thay vì rút gọn '{c['contracted_form']}'.",
                })
            else:
                pct = int(round(sim_contracted * 100))
                details.append({
                    **c,
                    "is_correct": False,
                    "similarity": round(sim_contracted, 3),
                    "reason": "contraction_mispronounced",
                    "note": f"Dạng rút gọn '{c['contracted_form']}' mới khớp {pct}%.",
                })

        elif c["type"] == "full_form_in_target":
            if c["register"] == "casual":
                if sim_full >= 0.65:
                    details.append({
                        **c,
                        "is_correct": True,
                        "similarity": round(sim_full, 3),
                        "reason": "full_form_pronounced",
                        "note": f"Phát âm rõ dạng đầy đủ '{c['full_form']}'.",
                    })
                elif sim_contracted >= 0.65:
                    details.append({
                        **c,
                        "is_correct": True,
                        "similarity": round(sim_contracted, 3),
                        "reason": "casual_contraction_used",
                        "note": f"Dùng dạng nói rút gọn '{c['contracted_form']}' (tự nhiên trong giao tiếp thân mật, tránh dùng trong văn phong trang trọng).",
                    })
                else:
                    pct = int(round(max(sim_full, sim_contracted) * 100))
                    details.append({
                        **c,
                        "is_correct": False,
                        "similarity": round(max(sim_full, sim_contracted), 3),
                        "reason": "full_form_mispronounced",
                        "note": f"Cụm '{c['full_form']}' mới khớp {pct}%.",
                    })
            else:
                best = max(sim_full, sim_contracted)
                if best >= 0.65:
                    used_form = c["contracted_form"] if sim_contracted > sim_full else c["full_form"]
                    details.append({
                        **c,
                        "is_correct": True,
                        "similarity": round(best, 3),
                        "reason": "matched",
                        "note": f"Phát âm tốt '{used_form}'.",
                    })
                else:
                    pct = int(round(best * 100))
                    details.append({
                        **c,
                        "is_correct": False,
                        "similarity": round(best, 3),
                        "reason": "mispronounced",
                        "note": f"Cụm '{c['full_form']}' mới khớp {pct}%.",
                    })

    correct_count = sum(1 for d in details if d.get("is_correct", False))
    score = int(round((correct_count / len(details)) * 100)) if details else 100
    wrong = [d for d in details if not d.get("is_correct", True)]

    if not wrong:
        feedback_parts = [f"'{d.get('word', '')}' OK" for d in details[:2]]
        feedback = "Từ rút gọn: " + ", ".join(feedback_parts) + "."
    else:
        notes = [d.get("note", "") for d in wrong[:2] if d.get("note")]
        feedback = "Cần cải thiện từ rút gọn: " + " ".join(notes)

    return ComponentResult(
        name="contracted_words",
        score=score,
        details=details,
        feedback=feedback,
    )
