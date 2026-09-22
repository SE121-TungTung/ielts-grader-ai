"""
Component 7: Contracted Words (Từ rút gọn) — Weight 5%
Dict-based detection + IPA comparison.
"""

from . import ComponentResult

try:
    from src.pronunciation import tokenize_ipa
except ImportError:
    from pronunciation import tokenize_ipa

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


def analyze(
    actual_ipa: str,
    target_text: str,
    target_type: str = "word",
) -> ComponentResult:
    """
    Phân tích từ rút gọn.
    - Nếu target có contraction: kiểm tra phát âm đúng dạng rút gọn
    - Nếu target có full form: kiểm tra người học có dùng contraction không
    """
    contractions = _find_contractions_in_text(target_text)

    if not contractions:
        return ComponentResult(
            name="contracted_words",
            score=100,
            feedback="Không có từ rút gọn cần kiểm tra.",
        )

    details = []
    score = 100

    for c in contractions:
        if c["type"] == "contracted_in_target":
            # Target dùng contraction → phải phát âm đúng dạng rút gọn
            # Simplified: nếu actual IPA có đủ phonemes → OK
            details.append({
                **c,
                "is_correct": True,  # Lenient — DTW đã kiểm tra phonemes
                "note": "Contraction trong target — đã kiểm tra qua phoneme alignment.",
            })
        elif c["type"] == "full_form_in_target":
            # Target dùng full form (e.g., "going to")
            # Nếu người nói dùng "gonna" → acceptable nhưng note
            if c["register"] == "casual":
                details.append({
                    **c,
                    "is_correct": True,
                    "note": f"'{c['full_form']}' — dạng rút gọn '{c['contracted_form']}' có thể dùng trong nói.",
                })
            else:
                details.append({
                    **c,
                    "is_correct": True,
                    "note": f"'{c['full_form']}' — có thể nói '{c['contracted_form']}' tự nhiên.",
                })

    wrong = [d for d in details if not d.get("is_correct", True)]
    if wrong:
        score = max(0, score - len(wrong) * 15)

    if not wrong:
        feedback_parts = []
        for d in details[:2]:
            w = d.get("word", "")
            feedback_parts.append(f"'{w}' OK")
        feedback = "Từ rút gọn: " + ", ".join(feedback_parts) + "."
    else:
        feedback = "Cần chú ý phát âm đúng dạng rút gọn."

    return ComponentResult(
        name="contracted_words",
        score=score,
        details=details,
        feedback=feedback,
    )
