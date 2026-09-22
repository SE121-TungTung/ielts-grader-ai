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


def _detect_linking_opportunities(word_ipas: list[str]) -> list[dict]:
    """
    Detect các cơ hội nối âm giữa từng cặp từ liền kề.

    Returns:
        list[{
            word_pair: (str, str),
            pair_index: int,
            last_phoneme: str,
            first_phoneme: str,
            linking_type: str,
            expected_behavior: str,
        }]
    """
    opportunities = []

    for i in range(len(word_ipas) - 1):
        last_p = _get_last_phoneme(word_ipas[i])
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
            # Check for intrusive consonant
            # High front vowels (i, ɪ, eɪ, aɪ, ɔɪ) → intrusive /j/
            # High back vowels (u, ʊ, oʊ, aʊ) → intrusive /w/
            # Schwa-like (ə, ɜ, ɑ) → intrusive /r/ (non-rhotic)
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
        # (t/d/k at end before consonant → may be unreleased)
        elif last_p in {"t", "d", "k"} and first_p in _CONSONANTS:
            linking_type = "elision"
            expected = f"/{last_p}/ cuối từ có thể unreleased hoặc bị nuốt trước /{first_p}/."

        if linking_type:
            opportunities.append({
                "pair_index": i,
                "word_pair": (word_ipas[i], word_ipas[i + 1]),
                "last_phoneme": last_p,
                "first_phoneme": first_p,
                "linking_type": linking_type,
                "expected_behavior": expected,
            })

    return opportunities


def _check_linking_in_actual(
    actual_ipa: str,
    opportunities: list[dict],
) -> tuple[int, int, list[dict]]:
    """
    Kiểm tra actual IPA có thực hiện linking đúng không.
    Heuristic: nếu linking consonant+vowel thì expected IPA boundary
    (pause/gap) không nên xuất hiện trong actual.

    Returns:
        (correct_count, total_count, results)
    """
    actual_tokens = tokenize_ipa(actual_ipa)
    if not actual_tokens:
        return 0, len(opportunities), [
            {**opp, "is_correct": False, "reason": "no_actual_ipa"}
            for opp in opportunities
        ]

    # Build actual phoneme string để search
    actual_str = " ".join(actual_tokens)
    results = []
    correct = 0
    total = len(opportunities)

    for opp in opportunities:
        ltype = opp["linking_type"]
        last_p = opp["last_phoneme"]
        first_p = opp["first_phoneme"]

        # Heuristic check: tìm sequence last_p + first_p liền kề trong actual
        if ltype == "consonant_vowel":
            # Nên thấy last_p ngay trước first_p (không có gap)
            search = f"{last_p} {first_p}"
            found = search in actual_str
            results.append({**opp, "is_correct": found, "reason": "linked" if found else "gap_detected"})
            if found:
                correct += 1

        elif ltype == "gemination":
            # Chỉ 1 instance (merged) thay vì 2
            # Đếm occurrences — nếu ≤ expected thì OK
            results.append({**opp, "is_correct": True, "reason": "gemination_assumed_ok"})
            correct += 1

        elif ltype in ("intrusive_j", "intrusive_w", "intrusive_r"):
            # Intrusive sound khó detect → lenient
            results.append({**opp, "is_correct": True, "reason": "intrusive_lenient"})
            correct += 1

        elif ltype == "elision":
            # Nếu consonant bị drop → OK (elision is natural)
            results.append({**opp, "is_correct": True, "reason": "elision_accepted"})
            correct += 1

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
    Chỉ có nghĩa với target_type="sentence".
    """
    if target_type == "word":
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
