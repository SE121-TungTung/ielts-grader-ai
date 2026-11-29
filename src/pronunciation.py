import torch
import librosa
import numpy as np
import os
import re
import traceback
import subprocess
import shutil
from typing import Optional
from transformers import (
    Wav2Vec2ForCTC, 
    Wav2Vec2CTCTokenizer, 
    Wav2Vec2FeatureExtractor
)

print("Loading Pronunciation module...")

MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
model = None
tokenizer = None
feature_extractor = None

def find_espeak_exe():
    candidates = [
        r"C:\Program Files\eSpeak NG\espeak-ng.exe",
        r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe",
        r"D:\Program Files\eSpeak NG\espeak-ng.exe"
    ]
    path_in_env = shutil.which("espeak-ng")
    if path_in_env: return path_in_env
    
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

ESPEAK_PATH = find_espeak_exe()
if ESPEAK_PATH:
    print(f"Found eSpeak at: {ESPEAK_PATH}")
else:
    print("WARNING: eSpeak-ng not found. IPA generation will fail.")

try:
    print("Loading Feature Extractor...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    
    print("Loading Tokenizer...")
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_ID)
    
    print("Loading Acoustic Model...")
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
    model.eval()
    
    print("Pronunciation module ready.")
except Exception as e:
    print(f"Failed to load AI model: {e}")
    traceback.print_exc()

def get_expected_ipa(text, accent: str = "US"):
    """Gọi subprocess espeak-ng.exe để lấy IPA chuẩn từ văn bản theo giọng US hoặc UK."""
    if not ESPEAK_PATH:
        return "N/A"
    
    try:
        voice = "en-gb" if str(accent).upper() == "UK" else "en-us"
        cmd = [ESPEAK_PATH, "-v", voice, "-q", "--ipa", text]
        
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            encoding='utf-8',
            startupinfo=startupinfo
        )
        
        if result.returncode == 0:
            return result.stdout.strip().replace('\n', ' ')
        else:
            return "N/A"
            
    except Exception as e:
        print(f"Subprocess error: {e}")
        return "N/A"

_ENGLISH_IPA_CHARS = set(
    "iɪeɛæɑɒɔʊuʌəɜɚɝoː"
    "pbtdkɡgf vθðszʃʒh"
    "mnŋlrwjʔ"
    "ˈˌ. |͡"
)
_ENGLISH_TOKEN_MASK: Optional[torch.Tensor] = None


def _get_english_token_mask(tok) -> torch.Tensor:
    """Cache mask allowing only English IPA symbols & CTC special tokens (blocks tone digits like '5')."""
    global _ENGLISH_TOKEN_MASK
    if _ENGLISH_TOKEN_MASK is not None:
        return _ENGLISH_TOKEN_MASK
    vocab = tok.get_vocab()
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    mask = torch.zeros(len(vocab), dtype=torch.bool)
    for token_str, idx in vocab.items():
        if idx in special_ids or token_str in ("<pad>", "<s>", "</s>", "<unk>", "|", " "):
            mask[idx] = True
            continue
        if any(ch.isdigit() for ch in token_str):
            continue
        if token_str and all(ch in _ENGLISH_IPA_CHARS for ch in token_str):
            mask[idx] = True
    _ENGLISH_TOKEN_MASK = mask
    return mask


def grade_pronunciation_advanced(audio_path, reference_text, accent: str = "US"):
    """
    Trả về chuỗi IPA thực tế (Audio) và IPA chuẩn (Text theo accent US hoặc UK).
    """
    actual_ipa = "N/A"
    if model and tokenizer and feature_extractor:
        try:
            y, sr = librosa.load(audio_path, sr=16000)
            
            input_values = feature_extractor(y, sampling_rate=16000, return_tensors="pt").input_values
            with torch.no_grad():
                logits = model(input_values).logits
                mask = _get_english_token_mask(tokenizer).to(logits.device)
                if mask.numel() == logits.shape[-1] and bool(mask.any()):
                    logits = logits.masked_fill(~mask.view(1, 1, -1), -1e9)
            
            predicted_ids = torch.argmax(logits, dim=-1)
            decoded = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            actual_ipa = re.sub(r"[0-9]+", "", decoded).strip()
            
        except Exception as e:
            print(f"AI IPA Error: {e}")
            actual_ipa = "Error"

    expected_ipa = get_expected_ipa(reference_text, accent=accent)

    return {
        "actual_ipa": actual_ipa,
        "expected_ipa": expected_ipa
    }


# ============================================================
# F0 PITCH-BASED SENTENCE STRESS ANALYSIS (Parselmouth/Praat)
# Chạy song song với DTW phoneme engine.
# Chỉ có nghĩa với target_type="sentence" (≥ 3 syllables).
# ============================================================

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
    _PARSELMOUTH_AVAILABLE = True
    print("Parselmouth available: sentence stress analysis enabled.")
except ImportError:
    _PARSELMOUTH_AVAILABLE = False
    print("WARNING: praat-parselmouth not installed. Sentence stress analysis disabled.")


def _extract_f0_peaks(audio_path: str) -> list[float]:
    """
    Trả về list F0 (Hz) tại mỗi voiced frame (20ms hop).
    Unvoiced frames (silence/consonants) → 0.0.
    """
    if not _PARSELMOUTH_AVAILABLE:
        return []
    try:
        sound = parselmouth.Sound(audio_path)
        pitch = praat_call(sound, "To Pitch", 0.0, 75.0, 600.0)
        n_frames = praat_call(pitch, "Get number of frames")
        f0_values: list[float] = []
        for i in range(1, int(n_frames) + 1):
            v = praat_call(pitch, "Get value in frame", i, "Hertz")
            f0_values.append(float(v) if v == v else 0.0)  # NaN → 0.0
        return f0_values
    except Exception as e:
        print(f"F0 extraction error: {e}")
        return []


def _get_expected_stress_positions(expected_ipa: str) -> list[int]:
    """
    Trả về list vị trí (index trong phoneme sequence) được đánh dấu
    stress (ˈ primary, ˌ secondary) trong eSpeak IPA output.
    """
    tokens = tokenize_ipa(expected_ipa)
    stressed: list[int] = []
    phoneme_idx = 0
    for tok in tokens:
        if tok in ("ˈ", "ˌ"):
            # Phoneme tiếp theo (index phoneme_idx) là stressed
            stressed.append(phoneme_idx)
        else:
            phoneme_idx += 1
    return stressed


def analyze_sentence_stress(
    audio_path: str,
    expected_ipa: str,
    target_type: str = "sentence",
) -> dict:
    """
    Phân tích trọng âm câu bằng F0 pitch từ audio.

    Returns:
        {
          "sentence_stress_score": int 0-100,   # 100 = perfect stress pattern
          "stress_details": list[dict],          # chi tiết từng vị trí stressed
          "f0_analysis_available": bool,
          "warning": str | None,                 # lý do nếu không thể phân tích
        }
    """
    # Chỉ phân tích khi target_type = sentence và parselmouth có sẵn
    if target_type != "sentence":
        return {
            "sentence_stress_score": None,
            "stress_details": [],
            "f0_analysis_available": False,
            "warning": "Sentence stress analysis chỉ áp dụng cho target_type='sentence'.",
        }

    if not _PARSELMOUTH_AVAILABLE:
        return {
            "sentence_stress_score": None,
            "stress_details": [],
            "f0_analysis_available": False,
            "warning": "praat-parselmouth chưa được cài đặt.",
        }

    try:
        # 1. Extract F0 frames (20ms mỗi frame)
        f0_frames = _extract_f0_peaks(audio_path)
        if not f0_frames:
            return {
                "sentence_stress_score": None,
                "stress_details": [],
                "f0_analysis_available": False,
                "warning": "Không trích xuất được F0 từ audio.",
            }

        # 2. Voiced frames = F0 > 0; lấy voiced segments
        voiced = [(i, v) for i, v in enumerate(f0_frames) if v > 0]
        if not voiced:
            return {
                "sentence_stress_score": 50,  # Không đủ dữ liệu → neutral score
                "stress_details": [],
                "f0_analysis_available": True,
                "warning": "Không phát hiện được voiced segments đủ để phân tích pitch.",
            }

        # 3. Phân chia voiced frames thành syllable-like chunks
        # Heuristic: nhóm voiced frames liên tục, ngắt tại unvoiced gaps ≥ 50ms (≥ 2.5 frames)
        FRAME_DURATION_MS = 20
        GAP_THRESHOLD_FRAMES = 3  # 60ms gap → word/syllable boundary

        syllable_groups: list[list[tuple[int, float]]] = []
        current_group: list[tuple[int, float]] = []
        prev_idx = -99

        for idx, val in voiced:
            if current_group and idx - prev_idx > GAP_THRESHOLD_FRAMES:
                syllable_groups.append(current_group)
                current_group = []
            current_group.append((idx, val))
            prev_idx = idx
        if current_group:
            syllable_groups.append(current_group)

        if not syllable_groups:
            return {
                "sentence_stress_score": 50,
                "stress_details": [],
                "f0_analysis_available": True,
                "warning": "Không đủ voiced segments để phân tích.",
            }

        # 4. Tính F0 trung bình mỗi syllable group
        syllable_f0: list[float] = [
            float(np.mean([v for _, v in grp])) for grp in syllable_groups
        ]

        # 5. Normalize F0 về 0-1 trong audio này (loại bỏ speaker pitch variation)
        f0_max = max(syllable_f0)
        f0_min = min(syllable_f0)
        f0_range = f0_max - f0_min if f0_max > f0_min else 1.0
        f0_norm = [(v - f0_min) / f0_range for v in syllable_f0]

        # 6. Lấy expected stress positions từ eSpeak IPA
        expected_stress_idx = _get_expected_stress_positions(expected_ipa)
        n_syllables = len(syllable_groups)

        # 7. Map expected stress positions → syllable groups (best effort)
        # eSpeak stress index → syllable group index (proportion-based)
        n_expected_phonemes = max(expected_stress_idx) + 1 if expected_stress_idx else 0
        stress_details: list[dict] = []
        matched = 0
        total_stressed = len(expected_stress_idx)

        for stress_phoneme_pos in expected_stress_idx:
            # Map phoneme position → syllable group index (linear interpolation)
            ratio = stress_phoneme_pos / max(n_expected_phonemes - 1, 1)
            syl_idx = min(int(ratio * n_syllables), n_syllables - 1)
            f0_at_stress = f0_norm[syl_idx]

            # Stressed syllable nên có F0 tương đối cao (> 0.4 normalized)
            # và nên là local maximum trong nhóm lân cận
            STRESS_F0_THRESHOLD = 0.4
            is_stressed_correctly = f0_at_stress >= STRESS_F0_THRESHOLD

            # Kiểm tra local maximum (so với ± 1 syllable)
            neighbors = [
                f0_norm[max(0, syl_idx - 1)],
                f0_norm[min(n_syllables - 1, syl_idx + 1)],
            ]
            is_local_peak = f0_at_stress >= max(neighbors) * 0.85

            correct = is_stressed_correctly or is_local_peak
            if correct:
                matched += 1

            stress_details.append({
                "expected_phoneme_idx": stress_phoneme_pos,
                "syllable_group_idx": syl_idx,
                "f0_normalized": round(f0_at_stress, 3),
                "is_correctly_stressed": correct,
            })

        # 8. Tính sentence_stress_score
        if total_stressed == 0:
            sentence_stress_score = 100  # Không có stress trong expected → auto pass
        else:
            accuracy = matched / total_stressed
            # Scale: 100 khi perfect, 50 khi 0% match (không phạt quá nặng)
            sentence_stress_score = int(50 + accuracy * 50)

        return {
            "sentence_stress_score": sentence_stress_score,
            "stress_details": stress_details,
            "f0_analysis_available": True,
            "warning": None,
        }

    except Exception as e:
        print(f"Sentence stress analysis error: {e}")
        return {
            "sentence_stress_score": None,
            "stress_details": [],
            "f0_analysis_available": False,
            "warning": f"Lỗi phân tích: {str(e)}",
        }



# Bảng đặc trưng IPA feature (place, manner, voicing).
# Mỗi phoneme → vector [place(0-7), manner(0-5), voiced(0/1)]
# place:  0=bilabial,1=labiodental,2=dental,3=alveolar,4=postalveolar,
#         5=palatal,6=velar,7=glottal; -1=vowel
# manner: 0=stop,1=fricative,2=affricate,3=nasal,4=lateral,5=approximant; -1=vowel
# voiced: 0=voiceless, 1=voiced; -1=N/A(vowel)
_IPA_FEATURES: dict[str, tuple] = {
    # --------- CONSONANTS ---------
    # Stops
    "p": (0, 0, 0), "b": (0, 0, 1),
    "t": (3, 0, 0), "d": (3, 0, 1),
    "k": (6, 0, 0), "ɡ": (6, 0, 1), "g": (6, 0, 1),
    "ʔ": (7, 0, 0),
    # Fricatives
    "f": (1, 1, 0), "v": (1, 1, 1),
    "θ": (2, 1, 0), "ð": (2, 1, 1),
    "s": (3, 1, 0), "z": (3, 1, 1),
    "ʃ": (4, 1, 0), "ʒ": (4, 1, 1),
    "h": (7, 1, 0),
    # Affricates
    "tʃ": (4, 2, 0), "dʒ": (4, 2, 1),
    "t͡ʃ": (4, 2, 0), "d͡ʒ": (4, 2, 1),
    # Nasals
    "m": (0, 3, 1), "n": (3, 3, 1), "ŋ": (6, 3, 1),
    # Laterals & Approximants
    "l": (3, 4, 1), "r": (3, 5, 1), "ɹ": (3, 5, 1),
    "j": (5, 5, 1), "w": (0, 5, 1),
    # --------- VOWELS (place=-1, manner=-1, voiced=-1) ---------
    "iː": (-1, -1, -1), "ɪ": (-1, -1, -1),
    "eɪ": (-1, -1, -1), "ɛ": (-1, -1, -1), "e": (-1, -1, -1),
    "æ": (-1, -1, -1),
    "ɑː": (-1, -1, -1), "ɑ": (-1, -1, -1),
    "ɒ": (-1, -1, -1), "ɔː": (-1, -1, -1), "ɔ": (-1, -1, -1),
    "oʊ": (-1, -1, -1), "ɔɪ": (-1, -1, -1),
    "ʊ": (-1, -1, -1), "uː": (-1, -1, -1),
    "aɪ": (-1, -1, -1), "aʊ": (-1, -1, -1),
    "ə": (-1, -1, -1), "ɜː": (-1, -1, -1), "ɜ": (-1, -1, -1),
    "ʌ": (-1, -1, -1),
    "ɪə": (-1, -1, -1), "eə": (-1, -1, -1), "ʊə": (-1, -1, -1),
    # Ký hiệu model có thể phát ra nhưng thiếu trước đây
    "i": (-1, -1, -1), "u": (-1, -1, -1), "o": (-1, -1, -1), "a": (-1, -1, -1),
    "ɐ": (-1, -1, -1), "ɨ": (-1, -1, -1), "ɵ": (-1, -1, -1), "ɯ": (-1, -1, -1),
    "ɾ": (3, 0, 1), "ɫ": (3, 4, 1), "ʍ": (0, 5, 0), "x": (6, 1, 0),
    "ɝ": (-1, -1, -1), "ɚ": (-1, -1, -1),
}

# Weights cho từng feature dimension khi tính distance
# place (0.5) > manner (0.35) > voicing (0.15) — voicing là feature dễ nhầm nhất
_FEATURE_WEIGHTS = (0.5, 0.35, 0.15)  # place, manner, voicing


def _ipa_feature_distance(p1: str, p2: str) -> float:
    """
    Tính IPA feature-based distance giữa 2 phoneme (0.0 = giống nhau, 1.0 = khác hoàn toàn).
    Dùng weighted Euclidean distance trên không gian [place, manner, voiced].
    """
    if p1 == p2:
        return 0.0

    # Cùng nguyên âm, chỉ khác độ dài (i vs iː) → gần đúng
    if p1.rstrip("ː") == p2.rstrip("ː"):
        return 0.15

    f1 = _IPA_FEATURES.get(p1)
    f2 = _IPA_FEATURES.get(p2)

    # Nếu 1 trong 2 không biết → max distance
    if f1 is None or f2 is None:
        return 1.0

    # Cả 2 là vowel → distance nhỏ hơn consonant mismatch
    if f1[0] == -1 and f2[0] == -1:
        return 0.3

    # 1 vowel 1 consonant → gần max
    if (f1[0] == -1) != (f2[0] == -1):
        return 0.9

    # Cả 2 consonant → tính weighted feature distance
    total = 0.0
    ranges = (7.0, 5.0, 1.0)  # max value mỗi dimension để normalize
    for i, (a, b, w) in enumerate(zip(f1, f2, _FEATURE_WEIGHTS)):
        total += w * (abs(a - b) / ranges[i])
    return min(total, 1.0)


# IPA tokenizer regex — ưu tiên polyphthong & affricate dài hơn trước
_IPA_TOKEN_PATTERN = re.compile(
    r"(t͡ʃ|d͡ʒ|tʃ|dʒ"          # affricates (multi-char first)
    r"|iː|ɑː|ɔː|uː|ɜː"          # long vowels
    r"|eɪ|aɪ|ɔɪ|aʊ|oʊ"          # diphthongs
    r"|ɪə|eə|ʊə"                 # centering diphthongs
    r"|ˈ|ˌ"                       # stress marks
    r"|[a-zæðŋɑɒɔəɛɜɪʊʌʍʔθʃʒɹɡɲβçħɫɬɱɳɴɻʂʈ]"  # single IPA chars
    r")"
)

_TOKEN_NORMALIZE: dict[str, list[str]] = {
    "r": ["ɹ"], "ɡ": ["g"], "ɐ": ["ə"],
    "ɚ": ["ə", "ɹ"], "ɝ": ["ɜː", "ɹ"],
    "t͡ʃ": ["tʃ"], "d͡ʒ": ["dʒ"],
}


def _normalize_tokens(tokens: list[str]) -> list[str]:
    """Chuẩn hoá ký hiệu để expected (eSpeak) và actual (wav2vec2) so sánh công bằng."""
    out: list[str] = []
    for tok in tokens:
        out.extend(_TOKEN_NORMALIZE.get(tok, [tok]))
    return out


def tokenize_ipa(ipa_string: str) -> list[str]:
    """Tách chuỗi IPA thành list phoneme tokens (bao gồm stress marks)."""
    if not ipa_string or ipa_string in ("N/A", "Error"):
        return []
    # Chuẩn hoá: bỏ space thừa, giữ stress
    cleaned = ipa_string.strip()
    tokens = _IPA_TOKEN_PATTERN.findall(cleaned)
    return _normalize_tokens(tokens)


def align_phonemes_dtw(actual_ipa_str: str, expected_ipa_str: str) -> list[dict]:
    """
    DTW alignment giữa actual IPA và expected IPA.
    Trả về list[dict] mỗi phần tử mô tả một cặp phoneme alignment.

    Returns:
        list of {
            phoneme_expected: str | None,
            phoneme_actual: str | None,
            is_correct: bool,
            error_type: "correct" | "substitution" | "deletion" | "insertion" | "stress_error",
            confidence: float  # 1 - distance
        }
    """
    actual_tokens = tokenize_ipa(actual_ipa_str)
    expected_tokens = tokenize_ipa(expected_ipa_str)

    if not expected_tokens:
        return []

    if not actual_tokens:
        # Mọi expected phoneme đều là deletion
        return [
            {
                "phoneme_expected": e,
                "phoneme_actual": None,
                "is_correct": False,
                "error_type": "deletion",
                "confidence": 0.0,
            }
            for e in expected_tokens
            if e not in ("ˈ", "ˌ")  # skip stress marks ở đây, xử lý riêng
        ]

    # Tách stress marks để xử lý riêng
    _STRESS = {"ˈ", "ˌ"}
    expected_stressed: set[int] = set()
    expected_clean: list[str] = []
    for tok in expected_tokens:
        if tok in _STRESS:
            # Đánh dấu phoneme liền sau là có stress
            expected_stressed.add(len(expected_clean))
        else:
            expected_clean.append(tok)

    actual_stressed: set[int] = set()
    actual_clean: list[str] = []
    for tok in actual_tokens:
        if tok in _STRESS:
            actual_stressed.add(len(actual_clean))
        else:
            actual_clean.append(tok)

    N, M = len(actual_clean), len(expected_clean)

    # Global alignment (Needleman-Wunsch có trọng số) — KHÔNG cho bỏ qua
    # đầu/cuối chuỗi miễn phí, mỗi lần chèn/xoá phải chịu gap penalty.
    DEL_PENALTY = 1.0   # expected có nhưng actual thiếu (nuốt âm)
    INS_PENALTY = 0.6   # actual có thừa

    cost = np.zeros((N + 1, M + 1))
    back = np.zeros((N + 1, M + 1), dtype=np.int8)  # 0=diag, 1=up(insert), 2=left(delete)
    for i in range(1, N + 1):
        cost[i, 0] = i * INS_PENALTY
        back[i, 0] = 1
    for j in range(1, M + 1):
        cost[0, j] = j * DEL_PENALTY
        back[0, j] = 2

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            sub = _ipa_feature_distance(actual_clean[i - 1], expected_clean[j - 1])
            diag = cost[i - 1, j - 1] + sub
            ins = cost[i - 1, j] + INS_PENALTY
            dele = cost[i, j - 1] + DEL_PENALTY
            # Hoà điểm ưu tiên diagonal
            if diag <= ins and diag <= dele:
                cost[i, j], back[i, j] = diag, 0
            elif ins <= dele:
                cost[i, j], back[i, j] = ins, 1
            else:
                cost[i, j], back[i, j] = dele, 2

    alignment: list[tuple[Optional[int], Optional[int]]] = []
    i, j = N, M
    while i > 0 or j > 0:
        move = back[i, j]
        if move == 0:
            alignment.append((i - 1, j - 1))
            i -= 1; j -= 1
        elif move == 1:
            alignment.append((i - 1, None))
            i -= 1
        else:
            alignment.append((None, j - 1))
            j -= 1

    alignment.reverse()

    # Build results
    results: list[dict] = []
    for (ai, ei) in alignment:
        a_phone = actual_clean[ai] if ai is not None else None
        e_phone = expected_clean[ei] if ei is not None else None

        if ai is None:
            # Expected phoneme bị thiếu trong actual → deletion
            results.append({
                "phoneme_expected": e_phone,
                "phoneme_actual": None,
                "is_correct": False,
                "error_type": "deletion",
                "confidence": 0.0,
            })
        elif ei is None:
            # Actual có phoneme thừa → insertion
            results.append({
                "phoneme_expected": None,
                "phoneme_actual": a_phone,
                "is_correct": False,
                "error_type": "insertion",
                "confidence": 0.0,
            })
        else:
            dist = _ipa_feature_distance(a_phone, e_phone)
            confidence = round(1.0 - dist, 3)

            # Kiểm tra stress error: expected có stress nhưng actual không (hoặc ngược lại)
            a_has_stress = ai in actual_stressed
            e_has_stress = ei in expected_stressed
            is_stress_err = bool(actual_stressed) and (a_has_stress != e_has_stress)

            if dist == 0.0 and not is_stress_err:
                results.append({
                    "phoneme_expected": e_phone,
                    "phoneme_actual": a_phone,
                    "is_correct": True,
                    "error_type": "correct",
                    "confidence": 1.0,
                })
            elif is_stress_err and dist == 0.0:
                results.append({
                    "phoneme_expected": e_phone,
                    "phoneme_actual": a_phone,
                    "is_correct": False,
                    "error_type": "stress_error",
                    "confidence": confidence,
                })
            else:
                results.append({
                    "phoneme_expected": e_phone,
                    "phoneme_actual": a_phone,
                    "is_correct": False,
                    "error_type": "substitution",
                    "confidence": confidence,
                })

    return results


def compute_practice_score(phoneme_results: list[dict]) -> int:
    """
    Tính điểm 0-100 từ kết quả DTW alignment.

    V2 — Normalized scoring:
    - Percentage-based thay vì penalty tuyệt đối → công bằng cho từ ngắn lẫn dài.
    - Vietnamese accent confusion matrix: giảm penalty cho lỗi hệ thống L1 transfer
      (ví dụ /θ/→/t/, /ð/→/d/) vì đây là đặc trưng accent, không phải lỗi nặng.
    """
    # ---------- VN Accent Confusion Matrix ----------
    # Các cặp âm mà người Việt thường đọc lệch do L1 transfer.
    # Value = severity (0.0 = bỏ qua, 1.0 = phạt đầy đủ)
    _VN_ACCENT_SEVERITY: dict[tuple[str, str], float] = {
        # θ/ð → t/d/s/z — rất phổ biến, accent feature
        ("θ", "t"): 0.3,  ("θ", "s"): 0.3,  ("θ", "f"): 0.4,
        ("ð", "d"): 0.3,  ("ð", "z"): 0.3,
        # r → ɹ (model artifact, cùng phoneme thực tế)
        ("r", "ɹ"): 0.0,  ("ɹ", "r"): 0.0,
        # æ/ɛ confusion — rất phổ biến ở người Việt
        ("æ", "ɛ"): 0.4,  ("ɛ", "æ"): 0.4,
        # ʌ/ə confusion — schwa vs strut, khó phân biệt
        ("ʌ", "ə"): 0.2,  ("ə", "ʌ"): 0.2,
        # Long/short vowel pairs — thường lẫn nhau
        ("iː", "ɪ"): 0.5, ("ɪ", "iː"): 0.5,
        # Chỉ thiếu/thừa độ dài — âm đúng
        ("iː", "i"): 0.25, ("i", "iː"): 0.25,
        ("uː", "u"): 0.25, ("u", "uː"): 0.25,
        ("ɑː", "ɑ"): 0.25, ("ɔː", "ɔ"): 0.25, ("ɜː", "ɜ"): 0.25,
        ("uː", "ʊ"): 0.5, ("ʊ", "uː"): 0.5,
    }

    # ---------- Error weights ----------
    ERROR_WEIGHTS = {
        "deletion":     1.0,   # Nuốt âm = lỗi nặng nhất (ảnh hưởng nghĩa)
        "substitution": 0.8,   # Đọc sai âm
        "stress_error": 0.5,   # Sai trọng âm
        "insertion":    0.4,   # Thêm âm thừa
    }

    expected_phonemes = [r for r in phoneme_results if r.get("phoneme_expected")]
    total_expected = len(expected_phonemes)

    if total_expected == 0:
        return 100

    correct_count = sum(1 for r in expected_phonemes if r.get("is_correct"))
    # Đúng âm nhưng sai độ dài (i vs iː) → tính nửa điểm
    correct_count += 0.5 * sum(
        1 for r in expected_phonemes
        if r.get("error_type") == "substitution"
        and r.get("phoneme_actual")
        and r["phoneme_actual"].rstrip("ː") == r["phoneme_expected"].rstrip("ː")
    )
    weighted_errors = 0.0

    for r in phoneme_results:
        error_type = r.get("error_type", "correct")
        if error_type == "correct":
            continue

        base_weight = ERROR_WEIGHTS.get(error_type, 0.0)

        # Áp dụng VN accent severity reduction cho substitution
        if error_type == "substitution":
            ep = r.get("phoneme_expected", "")
            ap = r.get("phoneme_actual", "")
            severity = _VN_ACCENT_SEVERITY.get((ep, ap))
            if severity is not None:
                base_weight *= severity

        weighted_errors += base_weight

    # Score = base_ratio - penalty
    base_ratio = correct_count / total_expected
    penalty_ratio = min(1.0, weighted_errors / total_expected)
    score = base_ratio * 70 + (1.0 - penalty_ratio) * 30  # 70% accuracy + 30% error penalty

    return max(0, min(100, int(round(score))))



def generate_rule_feedback(error_summary: dict, phoneme_results: list[dict]) -> str:
    """
    Sinh feedback tiếng Việt dựa trên rule theo loại lỗi.
    Ưu tiên 5 lỗi đầu tiên quan trọng nhất (theo penalty).
    """
    PRIORITY_ORDER = ["deletion", "substitution", "stress_error", "insertion"]

    # Gom lỗi theo loại
    errors_by_type: dict[str, list[dict]] = {t: [] for t in PRIORITY_ORDER}
    for r in phoneme_results:
        et = r.get("error_type", "correct")
        if et in errors_by_type:
            errors_by_type[et].append(r)

    feedback_lines: list[str] = []
    MAX_ITEMS = 5
    count = 0

    for error_type in PRIORITY_ORDER:
        for r in errors_by_type[error_type]:
            if count >= MAX_ITEMS:
                break

            ep = r.get("phoneme_expected") or ""
            ap = r.get("phoneme_actual") or ""

            if error_type == "deletion":
                if ep in ("s", "z", "t", "d", "k", "g", "l", "θ"):
                    line = f"• Bỏ sót âm đuôi /{ep}/. Trong IELTS, nuốt phụ âm cuối làm biến đổi nghĩa từ và thì ngữ pháp. Hãy giữ khẩu hình và phát âm rõ âm đuôi này."
                else:
                    line = f"• Bạn nuốt mất âm /{ep}/. Hãy mở khẩu hình và phát âm đầy đủ âm này trước khi chuyển sang âm kế tiếp."
            elif error_type == "substitution":
                # Lời khuyên khẩu hình chuyên sâu dựa trên cặp âm
                if ep in ("θ", "ð") and ap in ("s", "t", "d", "z", "f"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Cần đưa nhẹ đầu lưỡi ra kẹp giữa hai hàm răng và đẩy luồng hơi êm qua khe răng, tránh thụt lưỡi vào trong."
                elif ep == "ʃ" and ap in ("s", "tʃ"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Cần chu tròn môi vươn về phía trước như khi ra hiệu 'suỵt', thân lưỡi nâng cao về phía vòm họng."
                elif ep == "s" and ap == "ʃ":
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Đang chu môi quá nhiều; hãy kéo nhẹ khóe miệng sang hai bên như cười mỉm để xì luồng gió sắc."
                elif ep in ("tʃ", "dʒ"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Nâng đầu lưỡi chạm chân răng trên để nén hơi trong 1 tích tắc rồi mới bật xát ra ngoài với môi chu tròn."
                elif ep == "v" and ap in ("b", "w"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Răng cửa hàm trên PHẢI chạm nhẹ vào môi dưới và đẩy luồng hơi rung, không ngậm cả hai môi lại."
                elif ep == "æ" and ap in ("e", "ɑː", "ʌ"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Với âm /æ/ (a bẹt), cần hạ hàm dưới thật sâu và kéo rộng khóe miệng sang hai bên."
                elif ep in ("iː", "uː", "ɔː", "ɑː", "ɜː") and ap in ("ɪ", "ʊ", "ɒ", "ʌ", "ə"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Âm /{ep}/ là nguyên âm dài căng; hãy ngân dài âm ít nhất 1.5 giây và giữ cơ miệng chắc."
                elif ep in ("p", "t", "k") and ap in ("b", "d", "g"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Âm /{ep}/ là âm vô thanh; nén hơi và bật luồng gió mạnh mà cổ họng hoàn toàn không rung."
                elif ep in ("b", "d", "g") and ap in ("p", "t", "k"):
                    line = f"• Bạn đọc /{ap}/ thay vì /{ep}/: Âm /{ep}/ là âm hữu thanh; cần rung mạnh dây thanh quản khi bật âm."
                else:
                    line = f"• Bạn đọc lệch sang /{ap}/ thay vì /{ep}/. Hãy quan sát khẩu hình mẫu: cảm nhận vị trí tiếp xúc của lưỡi và điều chỉnh độ mở của môi."
            elif error_type == "stress_error":
                line = f"• Sai trọng âm tại âm /{ep}/. Hãy nâng cao độ giọng (pitch), kéo dài thời lượng và phát âm to hơn vào âm tiết mang trọng âm chính."
            elif error_type == "insertion":
                if ap == "s":
                    line = f"• Bạn thêm âm /s/ thừa không cần thiết (thói quen hay xì /s/ bừa bãi). Hãy ngắt âm dứt khoát theo phiên âm chuẩn."
                else:
                    line = f"• Bạn thêm âm /{ap}/ thừa vào từ. Tránh chèn thêm âm đệm khi phát âm."
            else:
                continue

            feedback_lines.append(line)
            count += 1

        if count >= MAX_ITEMS:
            break

    total_errors = sum(
        len(v) for v in errors_by_type.values()
    )

    if not feedback_lines:
        return "Tuyệt vời! Phát âm của bạn rất chuẩn. Hãy tiếp tục luyện tập để duy trì."

    intro = f"Phát hiện {total_errors} lỗi phát âm. Một số điểm cần cải thiện:\n"
    outro = "\nHãy luyện tập chậm từng âm một trước khi nói liên tục."
    return intro + "\n".join(feedback_lines) + outro