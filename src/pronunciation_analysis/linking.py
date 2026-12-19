"""
Component 4: Linking Sounds / Connected Speech (Nối âm) — Weight 15%
Rule-based detection dựa trên IPA word boundaries.
Chỉ áp dụng cho target_type="sentence" hoặc "phrase".
"""

from . import ComponentResult

try:
    from src.pronunciation import tokenize_ipa, get_expected_ipa
except ImportError:
    from pronunciation import tokenize_ipa, get_expected_ipa


# Phoneme sets cho rule matching
_CONSONANTS = {
    "p", "b", "t", "d", "k", "ɡ", "g", "ʔ",
    "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "tʃ", "dʒ", "t͡ʃ", "d͡ʒ",
    "m", "n", "ŋ",
    "l", "r", "ɹ", "j", "w",
}

_VOWELS = {
    "iː", "ɪ", "eɪ", "ɛ", "e", "æ", "ɑː", "ɑ", "ɒ", "ɔː", "ɔ",
    "oʊ", "ɔɪ", "ʊ", "uː", "aɪ", "aʊ", "ə", "ɜː", "ɜ", "ʌ",
    "ɪə", "eə", "ʊə", "i", "u", "a", "o",
}


def _get_last_phoneme(word_ipa: str) -> str | None:
    """Lấy phoneme cuối cùng của từ (bỏ stress marks)."""
    tokens = [t for t in tokenize_ipa(word_ipa) if t not in ("ˈ", "ˌ")]
    return tokens[-1] if tokens else None


def _get_first_phoneme(word_ipa: str) -> str | None:
    """Lấy phoneme đầu tiên của từ (bỏ stress marks)."""
    tokens = [t for t in tokenize_ipa(word_ipa) if t not in ("ˈ", "ˌ")]
    return tokens[0] if tokens else None


def _get_prev_phoneme(word_ipa: str) -> str | None:
    """Lấy phoneme kế cuối của từ (bỏ stress marks), phục vụ kiểm tra elision."""
    tokens = [t for t in tokenize_ipa(word_ipa) if t not in ("ˈ", "ˌ")]
    return tokens[-2] if len(tokens) >= 2 else None


def _strip_len(p: str) -> str:
    return p.rstrip("ː")


def _tok_match(a: str, b: str, allow_vowel_len: bool = True) -> bool:
    if a == b:
        return True
    if allow_vowel_len and (a in _VOWELS or b in _VOWELS):
        return _strip_len(a) == _strip_len(b)
    return False


def _has_adjacent_pair(
    tokens: list[str], first: str, second: str, allow_vowel_len: bool = True
) -> bool:
    for idx in range(len(tokens) - 1):
        if _tok_match(tokens[idx], first, allow_vowel_len) and _tok_match(
            tokens[idx + 1], second, allow_vowel_len
        ):
            return True
    return False


def _has_adjacent_triple(
    tokens: list[str], first: str, mid: str, third: str, allow_vowel_len: bool = True
) -> bool:
    for idx in range(len(tokens) - 2):
        if (
            _tok_match(tokens[idx], first, allow_vowel_len)
            and _tok_match(tokens[idx + 1], mid, False)
            and _tok_match(tokens[idx + 2], third, allow_vowel_len)
        ):
            return True
    return False


def _detect_linking_opportunities(word_ipas: list[str]) -> list[dict]:
    """
    Detect các cơ hội nối âm giữa từng cặp từ liền kề.

    Returns:
        list[{
            word_pair: (str, str),
            pair_index: int,
            last_phoneme: str,
            prev_phoneme: str | None,
            first_phoneme: str,
            linking_type: str,
            expected_behavior: str,
        }]
    """
    opportunities = []

    for i in range(len(word_ipas) - 1):
        last_p = _get_last_phoneme(word_ipas[i])
        prev_p = _get_prev_phoneme(word_ipas[i])
        first_p = _get_first_phoneme(word_ipas[i + 1])

        if not last_p or not first_p:
            continue

        linking_type = None
        expected = ""

        # Type 1: Consonant → Vowel (nối phụ âm sang nguyên âm)
        if last_p in _CONSONANTS and first_p in _VOWELS:
            linking_type = "consonant_vowel"
            expected = f"Nối /{last_p}/ sang /{first_p}/ — đọc liền, không ngắt."

        # Type 2: Same consonant at boundary (gemination → single release)
        elif last_p in _CONSONANTS and first_p in _CONSONANTS and last_p == first_p:
            linking_type = "gemination"
            expected = f"Hai /{last_p}/ liền nhau — chỉ release 1 lần."

        # Type 3: Vowel → Vowel (intrusive /j/, /w/, /r/)
        elif last_p in _VOWELS and first_p in _VOWELS:
            HIGH_FRONT = {"iː", "ɪ", "eɪ", "aɪ", "ɔɪ", "i"}
            HIGH_BACK = {"uː", "ʊ", "oʊ", "aʊ", "u"}
            SCHWA_LIKE = {"ə", "ɜː", "ɜ", "ɑː", "ɑ"}

            if last_p in HIGH_FRONT:
                linking_type = "intrusive_j"
                expected = f"Thêm /j/ nhẹ giữa /{last_p}/ và /{first_p}/."
            elif last_p in HIGH_BACK:
                linking_type = "intrusive_w"
                expected = f"Thêm /w/ nhẹ giữa /{last_p}/ và /{first_p}/."
            elif last_p in SCHWA_LIKE:
                linking_type = "intrusive_r"
                expected = f"Thêm /r/ nhẹ giữa /{last_p}/ và /{first_p}/ (linking R)."

        # Type 4: Stop consonant at end → check for elision
        elif last_p in {"t", "d", "k"} and first_p in _CONSONANTS:
            linking_type = "elision"
            expected = f"/{last_p}/ cuối từ có thể unreleased hoặc bị nuốt trước /{first_p}/."

        if linking_type:
            opportunities.append({
                "pair_index": i,
                "word_pair": (word_ipas[i], word_ipas[i + 1]),
                "last_phoneme": last_p,
                "prev_phoneme": prev_p,
                "first_phoneme": first_p,
                "linking_type": linking_type,
                "expected_behavior": expected,
            })

    return opportunities


_INTRUSIVE_GLIDES = {
    "intrusive_j": "j",
    "intrusive_w": "w",
    "intrusive_r": "ɹ",
}


def _check_linking_in_actual(
    actual_ipa: str,
    opportunities: list[dict],
) -> tuple[int, int, list[dict]]:
    """
    Kiểm tra thực tế trên actual_ipa cho cả 4 nhánh linking:
    - consonant_vowel: last_p + first_p liền kề (cho phép biến thể độ dài nguyên âm)
    - gemination: không tách thành 2 lần bật âm (last_p last_p) và không nuốt mất âm
    - intrusive_j/w/r: có âm trượt (/j/, /w/, /ɹ/) hoặc nối mượt nguyên âm không kèm glottal stop ʔ
    - elision: nối trực tiếp last_p->first_p hoặc nuốt stop để nối prev_p->first_p

    Returns:
        (correct_count, total_count, results)
    """
    actual_tokens = [t for t in tokenize_ipa(actual_ipa) if t not in ("ˈ", "ˌ")]
    if not actual_tokens:
        return 0, len(opportunities), [
            {**opp, "is_correct": False, "reason": "no_actual_ipa"}
            for opp in opportunities
        ]

    results = []
    correct = 0
    total = len(opportunities)

    for opp in opportunities:
        ltype = opp["linking_type"]
        last_p = opp["last_phoneme"]
        prev_p = opp.get("prev_phoneme")
        first_p = opp["first_phoneme"]

        if ltype == "consonant_vowel":
            found = _has_adjacent_pair(actual_tokens, last_p, first_p, allow_vowel_len=True)
            results.append({**opp, "is_correct": found, "reason": "linked" if found else "gap_detected"})
            if found:
                correct += 1

        elif ltype == "gemination":
            if _has_adjacent_pair(actual_tokens, last_p, last_p, allow_vowel_len=False):
                results.append({**opp, "is_correct": False, "reason": "double_release_detected"})
            elif last_p in actual_tokens:
                results.append({**opp, "is_correct": True, "reason": "gemination_merged"})
                correct += 1
            else:
                results.append({**opp, "is_correct": False, "reason": "gemination_omitted"})

        elif ltype in _INTRUSIVE_GLIDES:
            glide = _INTRUSIVE_GLIDES[ltype]
            if _has_adjacent_triple(actual_tokens, last_p, glide, first_p, allow_vowel_len=True):
                results.append({**opp, "is_correct": True, "reason": "intrusive_glide_detected"})
                correct += 1
            elif _has_adjacent_pair(actual_tokens, last_p, first_p, allow_vowel_len=True):
                results.append({**opp, "is_correct": True, "reason": "smooth_vowel_link"})
                correct += 1
            else:
                results.append({**opp, "is_correct": False, "reason": "glottal_stop_or_break"})

        elif ltype == "elision":
            if _has_adjacent_pair(actual_tokens, last_p, first_p, allow_vowel_len=False):
                results.append({**opp, "is_correct": True, "reason": "articulated_linked"})
                correct += 1
            elif prev_p and _has_adjacent_pair(actual_tokens, prev_p, first_p, allow_vowel_len=True):
                results.append({**opp, "is_correct": True, "reason": "elision_applied"})
                correct += 1
            else:
                results.append({**opp, "is_correct": False, "reason": "elision_broken_or_epenthesis"})

        else:
            results.append({**opp, "is_correct": True, "reason": "unknown_type"})
            correct += 1

    return correct, total, results


def analyze(
    actual_ipa: str,
    expected_ipa: str,
    target_text: str,
    target_type: str = "sentence",
) -> ComponentResult:
    """
    Phân tích nối âm giữa các từ.
    Chỉ có nghĩa với target_type="sentence" hoặc "phrase".
    """
    if target_type in ("word", "ipa"):
        return ComponentResult(
            name="linking", score=100, available=False,
            feedback="", warning="Linking chỉ áp dụng cho câu/cụm từ.",
        )

    word_ipas = [w.strip() for w in expected_ipa.split() if w.strip()]
    if len(word_ipas) < 2:
        return ComponentResult(
            name="linking", score=100,
            feedback="Chỉ có 1 từ — không cần kiểm tra nối âm.",
        )

    # Detect opportunities
    opportunities = _detect_linking_opportunities(word_ipas)
    if not opportunities:
        return ComponentResult(
            name="linking", score=100,
            feedback="Không phát hiện cơ hội nối âm giữa các từ.",
        )

    # Check actual
    correct, total, details = _check_linking_in_actual(actual_ipa, opportunities)

    score = int((correct / total) * 100) if total > 0 else 100

    wrong = [d for d in details if not d.get("is_correct", True)]
    if not wrong:
        feedback = f"Nối âm tốt: {total} điểm nối âm đều được thực hiện."
    else:
        parts = []
        for d in wrong[:3]:
            parts.append(d.get("expected_behavior", ""))
        feedback = "Cần cải thiện nối âm: " + " | ".join(parts)

    return ComponentResult(
        name="linking",
        score=score,
        details=details,
        feedback=feedback,
    )
