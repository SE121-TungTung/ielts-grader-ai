import torch
import librosa
import numpy as np
import math
import os
import re
import traceback
import subprocess
import shutil
from collections import Counter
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


_ALIGNMENT_VOWELS = {
    "iː", "ɪ", "eɪ", "ɛ", "e", "æ", "ɑː", "ɑ", "ɒ", "ɔː", "ɔ",
    "oʊ", "ɔɪ", "ʊ", "uː", "aɪ", "aʊ", "ə", "ɜː", "ɜ", "ʌ",
    "ɪə", "eə", "ʊə", "i", "u", "a", "o", "ɐ", "ɨ", "ɵ", "ɯ", "ɝ", "ɚ",
}

_VOCAB_ALIAS_CANDIDATES: dict[str, tuple[str, ...]] = {
    "g": ("ɡ", "g"),
    "ɡ": ("ɡ", "g"),
    "r": ("ɹ", "r"),
    "ɹ": ("ɹ", "r"),
    "tʃ": ("tʃ", "t͡ʃ"),
    "t͡ʃ": ("t͡ʃ", "tʃ"),
    "dʒ": ("dʒ", "d͡ʒ"),
    "d͡ʒ": ("d͡ʒ", "dʒ"),
    "ɛ": ("ɛ", "e"),
    "e": ("e", "ɛ"),
}


def _ctc_viterbi_align(
    log_probs: np.ndarray,
    token_ids: list[int],
    blank_id: int,
) -> list[tuple[int, int, float]]:
    """
    Standard CTC Viterbi forced alignment over log_probs [T, V].
    Returns list of (start_frame, end_frame, mean_log_prob) for each token in token_ids.
    """
    if log_probs.ndim != 2:
        return []
    T, _ = log_probs.shape
    L = len(token_ids)
    if T == 0 or L == 0 or T < L:
        return []

    S = 2 * L + 1
    # Extended sequence: [blank, tok_0, blank, tok_1, ..., blank]
    states = np.full(S, blank_id, dtype=np.int32)
    states[1::2] = np.asarray(token_ids, dtype=np.int32)

    neg_inf = -1e9
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = float(log_probs[0, states[0]])
    if S > 1:
        dp[0, 1] = float(log_probs[0, states[1]])

    for t in range(1, T):
        frame_lp = log_probs[t]
        prev = dp[t - 1]
        for s in range(S):
            best_prev = s
            best_val = prev[s]
            if s - 1 >= 0 and prev[s - 1] > best_val:
                best_val = prev[s - 1]
                best_prev = s - 1
            if (
                s >= 2
                and states[s] != blank_id
                and states[s] != states[s - 2]
                and prev[s - 2] > best_val
            ):
                best_val = prev[s - 2]
                best_prev = s - 2
            if best_val > neg_inf * 0.5:
                dp[t, s] = best_val + float(frame_lp[states[s]])
                back[t, s] = best_prev

    end_candidates = [S - 1]
    if S >= 2:
        end_candidates.append(S - 2)
    cur_s = max(end_candidates, key=lambda idx: dp[T - 1, idx])
    if dp[T - 1, cur_s] <= neg_inf * 0.5:
        return []

    path = np.zeros(T, dtype=np.int32)
    path[T - 1] = cur_s
    for t in range(T - 1, 0, -1):
        cur_s = int(back[t, cur_s])
        path[t - 1] = cur_s

    # Extract contiguous frame span per token index k (state index 2*k + 1)
    spans: list[tuple[int, int, float]] = []
    for k in range(L):
        target_state = 2 * k + 1
        frames = np.where(path == target_state)[0]
        if len(frames) == 0:
            # Fallback if a token was somehow skipped (should not happen in valid CTC path)
            prev_end = spans[-1][1] if spans else 0
            f = min(T - 1, prev_end)
            spans.append((f, f, float(log_probs[f, token_ids[k]])))
        else:
            start_f = int(frames[0])
            end_f = int(frames[-1])
            mean_lp = float(np.mean(log_probs[frames, token_ids[k]]))
            spans.append((start_f, end_f, mean_lp))
    return spans


def _map_phoneme_to_vocab_ids(phoneme: str, vocab: dict[str, int]) -> list[int]:
    """Map an IPA phoneme token to one or more CTC vocabulary token IDs."""
    if not phoneme or phoneme in ("ˈ", "ˌ"):
        return []
    if phoneme in vocab:
        return [vocab[phoneme]]
    for cand in _VOCAB_ALIAS_CANDIDATES.get(phoneme, ()):
        if cand in vocab:
            return [vocab[cand]]
    ids: list[int] = []
    for ch in phoneme:
        if ch in ("ˈ", "ˌ", "͡"):
            continue
        if ch in vocab:
            ids.append(vocab[ch])
        else:
            for cand in _VOCAB_ALIAS_CANDIDATES.get(ch, ()):
                if cand in vocab:
                    ids.append(vocab[cand])
                    break
    return ids


def _greedy_ctc_frame_spans(
    log_probs: np.ndarray,
    tok,
    blank_id: int,
    audio_duration: float,
) -> list[dict]:
    """Fallback greedy CTC frame spans when expected IPA cannot be forced-aligned."""
    if log_probs.ndim != 2 or log_probs.shape[0] == 0 or audio_duration <= 0:
        return []
    T = log_probs.shape[0]
    frame_dur = audio_duration / T
    pred_ids = np.argmax(log_probs, axis=-1)
    spans: list[dict] = []
    cur_id: Optional[int] = None
    start_f = 0
    for t, tid in enumerate(pred_ids):
        tid_int = int(tid)
        if tid_int == blank_id:
            if cur_id is not None:
                end_f = t - 1
                phon = tok.convert_ids_to_tokens([cur_id])[0]
                mean_lp = float(np.mean(log_probs[start_f:end_f + 1, cur_id]))
                spans.append({
                    "phoneme": phon,
                    "start_sec": round(start_f * frame_dur, 4),
                    "end_sec": round((end_f + 1) * frame_dur, 4),
                    "confidence": round(float(np.exp(mean_lp)), 4),
                })
                cur_id = None
            continue
        if tid_int != cur_id:
            if cur_id is not None:
                end_f = t - 1
                phon = tok.convert_ids_to_tokens([cur_id])[0]
                mean_lp = float(np.mean(log_probs[start_f:end_f + 1, cur_id]))
                spans.append({
                    "phoneme": phon,
                    "start_sec": round(start_f * frame_dur, 4),
                    "end_sec": round((end_f + 1) * frame_dur, 4),
                    "confidence": round(float(np.exp(mean_lp)), 4),
                })
            cur_id = tid_int
            start_f = t
    if cur_id is not None:
        end_f = T - 1
        phon = tok.convert_ids_to_tokens([cur_id])[0]
        mean_lp = float(np.mean(log_probs[start_f:end_f + 1, cur_id]))
        spans.append({
            "phoneme": phon,
            "start_sec": round(start_f * frame_dur, 4),
            "end_sec": round((end_f + 1) * frame_dur, 4),
            "confidence": round(float(np.exp(mean_lp)), 4),
        })
    return spans


def extract_ctc_alignment_timestamps(
    logits: torch.Tensor,
    tok,
    expected_ipa: str,
    audio_duration: float,
) -> dict:
    """
    Extract phoneme-level and word/syllable-level timestamps directly from Wav2Vec2 CTC logits.
    Returns:
        {
            "phoneme_timestamps": list[dict],
            "word_timestamps": list[dict],
        }
    """
    if logits is None or tok is None or audio_duration <= 0:
        return {"phoneme_timestamps": [], "word_timestamps": []}

    lp_tensor = torch.log_softmax(logits[0], dim=-1).detach().cpu().numpy()
    T = lp_tensor.shape[0]
    if T == 0:
        return {"phoneme_timestamps": [], "word_timestamps": []}

    vocab = tok.get_vocab()
    blank_id = getattr(tok, "pad_token_id", None)
    if blank_id is None:
        blank_id = vocab.get("<pad>", 0)

    if not expected_ipa or expected_ipa in ("N/A", "Error"):
        return {"phoneme_timestamps": [], "word_timestamps": []}

    raw_words = [w.strip() for w in expected_ipa.split() if w.strip()]
    if not raw_words:
        return {"phoneme_timestamps": [], "word_timestamps": []}

    # Build flat list of phoneme entries with (word_idx, syllable_idx, stress flags, vocab_ids)
    phoneme_entries: list[dict] = []
    word_meta: list[dict] = []
    flat_token_ids: list[int] = []

    for w_idx, w_ipa in enumerate(raw_words):
        tokens = tokenize_ipa(w_ipa)
        syl_idx = -1
        pending_primary = False
        pending_secondary = False
        # Track syllable stress per word
        syl_stress: dict[int, tuple[bool, bool]] = {}
        w_phonemes: list[dict] = []

        for tok_str in tokens:
            if tok_str == "ˈ":
                pending_primary = True
                continue
            if tok_str == "ˌ":
                pending_secondary = True
                continue

            is_vowel = tok_str in _ALIGNMENT_VOWELS or tok_str.rstrip("ː") in _ALIGNMENT_VOWELS
            if is_vowel:
                syl_idx += 1
                syl_stress[syl_idx] = (pending_primary, pending_secondary)
                pending_primary = False
                pending_secondary = False
                eff_syl = syl_idx
            else:
                eff_syl = max(0, syl_idx)

            v_ids = _map_phoneme_to_vocab_ids(tok_str, vocab)
            entry = {
                "phoneme": tok_str,
                "word_idx": w_idx,
                "syllable_idx": eff_syl,
                "is_vowel": is_vowel,
                "vocab_ids": v_ids,
                "token_start_idx": len(flat_token_ids),
                "token_count": len(v_ids),
            }
            flat_token_ids.extend(v_ids)
            w_phonemes.append(entry)
            phoneme_entries.append(entry)

        # If a word had no vowel nucleus detected, ensure syllable 0 exists
        if syl_idx == -1 and w_phonemes:
            syl_stress[0] = (pending_primary, pending_secondary)
        # Apply stress flags after knowing whether onset consonants preceded stressed vowel
        for entry in w_phonemes:
            p_flag, s_flag = syl_stress.get(entry["syllable_idx"], (False, False))
            entry["is_primary_stress"] = p_flag
            entry["is_secondary_stress"] = s_flag

        word_meta.append({
            "word_idx": w_idx,
            "word_ipa": w_ipa,
            "syl_stress": syl_stress,
        })

    if not flat_token_ids or T < len(flat_token_ids):
        fallback_spans = _greedy_ctc_frame_spans(lp_tensor, tok, int(blank_id), audio_duration)
        return {"phoneme_timestamps": fallback_spans, "word_timestamps": []}

    aligned_spans = _ctc_viterbi_align(lp_tensor, flat_token_ids, int(blank_id))
    if not aligned_spans:
        fallback_spans = _greedy_ctc_frame_spans(lp_tensor, tok, int(blank_id), audio_duration)
        return {"phoneme_timestamps": fallback_spans, "word_timestamps": []}

    frame_dur = audio_duration / T
    phoneme_timestamps: list[dict] = []

    V = lp_tensor.shape[1]
    eng_mask_t = _get_english_token_mask(tok)
    if eng_mask_t is not None and eng_mask_t.numel() == V:
        nonblank_mask = eng_mask_t.detach().cpu().numpy().astype(bool).copy()
    else:
        nonblank_mask = np.ones(V, dtype=bool)
    if 0 <= int(blank_id) < V:
        nonblank_mask[int(blank_id)] = False
    if not bool(nonblank_mask.any()):
        nonblank_mask = np.ones(V, dtype=bool)
    nonblank_ids = np.where(nonblank_mask)[0]

    for entry in phoneme_entries:
        cnt = entry["token_count"]
        if cnt <= 0:
            continue
        t_start = entry["token_start_idx"]
        sub_spans = aligned_spans[t_start:t_start + cnt]
        if not sub_spans:
            continue
        s_f = sub_spans[0][0]
        e_f = sub_spans[-1][1]
        mean_lp = float(np.mean([sp[2] for sp in sub_spans]))

        gop_vals: list[float] = []
        competitor_counts: Counter[int] = Counter()
        for k, sp in enumerate(sub_spans):
            tid = flat_token_ids[t_start + k]
            sp_s = max(0, int(sp[0]))
            sp_e = min(T - 1, int(sp[1]))
            if sp_e < sp_s:
                continue
            for f in range(sp_s, sp_e + 1):
                nb_scores = lp_tensor[f, nonblank_ids]
                best_pos = int(np.argmax(nb_scores))
                best_score = float(nb_scores[best_pos])
                best_id = int(nonblank_ids[best_pos])
                gop_vals.append(float(lp_tensor[f, tid]) - best_score)
                competitor_counts[best_id] += 1

        gop_score = round(float(np.mean(gop_vals)), 4) if gop_vals else None
        competitor_tok = None
        if competitor_counts:
            top_comp_id = competitor_counts.most_common(1)[0][0]
            try:
                competitor_tok = tok.convert_ids_to_tokens(int(top_comp_id))
            except Exception:
                competitor_tok = None

        pt_dict = {
            "phoneme": entry["phoneme"],
            "word_idx": entry["word_idx"],
            "syllable_idx": entry["syllable_idx"],
            "start_sec": round(s_f * frame_dur, 4),
            "end_sec": round((e_f + 1) * frame_dur, 4),
            "confidence": round(float(np.exp(mean_lp)), 4),
            "is_stressed": bool(entry["is_primary_stress"] or entry["is_secondary_stress"]),
            "is_primary_stress": bool(entry["is_primary_stress"]),
            "is_secondary_stress": bool(entry["is_secondary_stress"]),
        }
        if gop_score is not None:
            pt_dict["gop"] = gop_score
            pt_dict["competitor"] = competitor_tok
        phoneme_timestamps.append(pt_dict)

    # Aggregate into word_timestamps & syllable spans
    word_timestamps: list[dict] = []
    for wm in word_meta:
        w_idx = wm["word_idx"]
        w_phons = [pt for pt in phoneme_timestamps if pt["word_idx"] == w_idx]
        if not w_phons:
            continue
        syl_map: dict[int, list[dict]] = {}
        for pt in w_phons:
            syl_map.setdefault(pt["syllable_idx"], []).append(pt)
        syllables: list[dict] = []
        for s_idx in sorted(syl_map.keys()):
            grp = syl_map[s_idx]
            p_stress, s_stress = wm["syl_stress"].get(s_idx, (False, False))
            syllables.append({
                "syllable_idx": s_idx,
                "start_sec": min(g["start_sec"] for g in grp),
                "end_sec": max(g["end_sec"] for g in grp),
                "is_primary_stress": p_stress,
                "is_secondary_stress": s_stress,
            })
        word_timestamps.append({
            "word_idx": w_idx,
            "word_ipa": wm["word_ipa"],
            "start_sec": min(g["start_sec"] for g in w_phons),
            "end_sec": max(g["end_sec"] for g in w_phons),
            "syllables": syllables,
        })

    return {
        "phoneme_timestamps": phoneme_timestamps,
        "word_timestamps": word_timestamps,
    }


def grade_pronunciation_advanced(
    audio_path,
    reference_text,
    accent: str = "US",
    target_type: str = "word",
):
    """
    Trả về chuỗi IPA thực tế (Audio), IPA chuẩn (Text theo accent US hoặc UK),
    và CTC alignment timestamps ở mức phoneme / syllable / word.
    """
    if target_type == "ipa":
        expected_ipa = (reference_text or "").strip().strip("/").strip() or "N/A"
    else:
        expected_ipa = get_expected_ipa(reference_text, accent=accent)

    actual_ipa = "N/A"
    phoneme_timestamps: list[dict] = []
    word_timestamps: list[dict] = []
    audio_duration = 0.0

    if model and tokenizer and feature_extractor:
        try:
            y, sr = librosa.load(audio_path, sr=16000)
            audio_duration = float(len(y) / 16000.0) if len(y) > 0 else 0.0

            input_values = feature_extractor(y, sampling_rate=16000, return_tensors="pt").input_values
            with torch.no_grad():
                logits = model(input_values).logits
                mask = _get_english_token_mask(tokenizer).to(logits.device)
                if mask.numel() == logits.shape[-1] and bool(mask.any()):
                    logits = logits.masked_fill(~mask.view(1, 1, -1), -1e9)

            predicted_ids = torch.argmax(logits, dim=-1)
            decoded = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            actual_ipa = re.sub(r"[0-9]+", "", decoded).strip()

            align_data = extract_ctc_alignment_timestamps(
                logits=logits,
                tok=tokenizer,
                expected_ipa=expected_ipa,
                audio_duration=audio_duration,
            )
            phoneme_timestamps = align_data.get("phoneme_timestamps", [])
            word_timestamps = align_data.get("word_timestamps", [])

        except Exception as e:
            print(f"AI IPA Error: {e}")
            actual_ipa = "Error"

    phoneme_gop = [
        {
            "phoneme": p["phoneme"],
            "gop": p.get("gop"),
            "competitor": p.get("competitor"),
        }
        for p in phoneme_timestamps
        if "gop" in p
    ]

    return {
        "actual_ipa": actual_ipa,
        "expected_ipa": expected_ipa,
        "phoneme_timestamps": phoneme_timestamps,
        "phoneme_gop": phoneme_gop,
        "word_timestamps": word_timestamps,
        "audio_duration": audio_duration,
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



GOP_ACCEPT_THRESHOLD = float(os.getenv("PRONUNCIATION_GOP_ACCEPT", "-1.5"))


def _phoneme_matches(p1: str, p2: str) -> bool:
    if not p1 or not p2:
        return False
    n1 = _normalize_tokens([p1])
    n2 = _normalize_tokens([p2])
    if n1 == n2:
        return True
    s1 = _normalize_tokens([p1.rstrip("ː")])
    s2 = _normalize_tokens([p2.rstrip("ː")])
    return s1 == s2


def fuse_dtw_with_gop(
    dtw_results: list[dict],
    phoneme_gop: list[dict],
    accept_threshold: float = GOP_ACCEPT_THRESHOLD,
) -> list[dict]:
    """Downgrade false DTW errors when forced-alignment GOP shows the expected phoneme was produced."""
    if not phoneme_gop:
        return dtw_results

    fused: list[dict] = []
    gi = 0
    n_gop = len(phoneme_gop)

    for entry in dtw_results:
        item = dict(entry)
        et = item.get("error_type", "correct")
        ep = item.get("phoneme_expected") or ""

        if et == "insertion" or not ep:
            fused.append(item)
            continue

        matched_gop = None
        for j in range(gi, min(n_gop, gi + 3)):
            if _phoneme_matches(phoneme_gop[j].get("phoneme", ""), ep):
                matched_gop = phoneme_gop[j]
                gi = j + 1
                break

        if (
            matched_gop is not None
            and matched_gop.get("gop") is not None
            and et in ("substitution", "deletion")
        ):
            gop_val = float(matched_gop["gop"])
            if gop_val >= accept_threshold:
                item["phoneme_actual"] = ep
                item["is_correct"] = True
                item["error_type"] = "correct"
                item["confidence"] = round(float(math.exp(gop_val)), 4)
                item["accepted_by_gop"] = True

        fused.append(item)

    # Drop insertions sandwiched directly between two correct expected phonemes
    cleaned: list[dict] = []
    for idx, item in enumerate(fused):
        if item.get("error_type") == "insertion":
            prev_item = None
            for p_idx in range(idx - 1, -1, -1):
                if fused[p_idx].get("error_type") != "insertion":
                    prev_item = fused[p_idx]
                    break
            next_item = None
            for n_idx in range(idx + 1, len(fused)):
                if fused[n_idx].get("error_type") != "insertion":
                    next_item = fused[n_idx]
                    break
            if (
                prev_item is not None
                and next_item is not None
                and prev_item.get("is_correct")
                and next_item.get("is_correct")
            ):
                continue
        cleaned.append(item)

    return cleaned


def build_aligned_actual_ipa(fused: list[dict], expected_ipa: str = "") -> str:
    """Reconstruct actual IPA string from aligned/fused phoneme entries,
    projecting word-boundary spaces from expected_ipa when multi-word."""
    if not fused:
        return ""

    def _flat_join() -> str:
        parts: list[str] = []
        for item in fused:
            if item.get("error_type") == "deletion":
                continue
            ap = item.get("phoneme_actual") or ""
            if ap:
                parts.append(ap)
        return "".join(parts)

    if not expected_ipa or expected_ipa in ("N/A", "Error"):
        return _flat_join()

    raw_words = [w for w in expected_ipa.strip().split() if w]
    if len(raw_words) <= 1:
        return _flat_join()

    _stress = {"ˈ", "ˌ"}
    word_lengths = [
        len([tok for tok in tokenize_ipa(w) if tok not in _stress])
        for w in raw_words
    ]
    word_lengths = [ln for ln in word_lengths if ln > 0]
    if len(word_lengths) <= 1:
        return _flat_join()

    expected_entry_count = sum(
        1 for item in fused if item.get("error_type") != "insertion"
    )
    if expected_entry_count != sum(word_lengths):
        return _flat_join()

    word_buffers: list[list[str]] = [[] for _ in word_lengths]
    word_idx = 0
    consumed_in_word = 0

    for item in fused:
        et = item.get("error_type", "correct")
        ap = item.get("phoneme_actual") or ""

        if et == "insertion":
            target_w = (
                0
                if (word_idx == 0 and consumed_in_word == 0)
                else (word_idx if consumed_in_word > 0 else max(0, word_idx - 1))
            )
            if ap:
                word_buffers[target_w].append(ap)
            continue

        while (
            word_idx < len(word_lengths) - 1
            and consumed_in_word >= word_lengths[word_idx]
        ):
            word_idx += 1
            consumed_in_word = 0

        if et != "deletion" and ap:
            word_buffers[word_idx].append(ap)
        consumed_in_word += 1

    non_empty_words = ["".join(buf) for buf in word_buffers if buf]
    return " ".join(non_empty_words)


def project_word_spaces_to_actual_ipa(actual_ipa: str, expected_ipa: str) -> str:
    """Project word boundaries from expected_ipa onto raw actual_ipa via DTW."""
    if (
        not actual_ipa
        or actual_ipa in ("N/A", "Error")
        or not expected_ipa
        or expected_ipa in ("N/A", "Error")
        or " " not in expected_ipa.strip()
    ):
        return actual_ipa
    aligned = align_phonemes_dtw(actual_ipa, expected_ipa)
    return build_aligned_actual_ipa(aligned, expected_ipa) or actual_ipa


def generate_rule_feedback(error_summary: dict, phoneme_results: list[dict]) -> str:
    """
    Sinh tối đa 3 mẹo khẩu hình tiếng Việt ngắn gọn (dạng bullet '- ...').
    Không có dòng mở đầu/kết thúc.
    """
    PRIORITY_ORDER = ["deletion", "substitution", "stress_error", "insertion"]

    errors_by_type: dict[str, list[dict]] = {t: [] for t in PRIORITY_ORDER}
    for r in phoneme_results:
        et = r.get("error_type", "correct")
        if et in errors_by_type:
            errors_by_type[et].append(r)

    feedback_lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    MAX_ITEMS = 3

    for error_type in PRIORITY_ORDER:
        for r in errors_by_type[error_type]:
            if len(feedback_lines) >= MAX_ITEMS:
                break

            ep = r.get("phoneme_expected") or ""
            ap = r.get("phoneme_actual") or ""
            key = (error_type, ep, ap)
            if key in seen:
                continue
            seen.add(key)

            if error_type == "deletion":
                if ep in ("s", "z", "t", "d", "k", "g", "l", "θ"):
                    line = f"- Đừng nuốt âm cuối /{ep}/ — giữ khẩu hình và bật rõ âm này."
                else:
                    line = f"- Thiếu âm /{ep}/ — phát âm đủ trước khi chuyển sang âm kế."
            elif error_type == "substitution":
                if ep in ("θ", "ð") and ap in ("s", "t", "d", "z", "f"):
                    line = f"- /{ep}/ (bạn đọc /{ap}/): đặt đầu lưỡi giữa hai hàm răng, thổi hơi nhẹ."
                elif ep == "ʃ" and ap in ("s", "tʃ"):
                    line = f'- /ʃ/ (bạn đọc /{ap}/): chu tròn môi như khi nói "suỵt", hơi thoát liên tục.'
                elif ep == "s" and ap == "ʃ":
                    line = "- /s/ (bạn đọc /ʃ/): kéo khóe miệng sang hai bên, không chu môi."
                elif ep in ("tʃ", "dʒ"):
                    line = f"- /{ep}/ (bạn đọc /{ap}/): đầu lưỡi chạm chân răng trên, nén hơi rồi bật xát."
                elif ep == "v" and ap in ("b", "w"):
                    line = f"- /v/ (bạn đọc /{ap}/): răng trên chạm nhẹ môi dưới, rung dây thanh."
                elif ep == "ŋ" and ap == "n":
                    line = "- /ŋ/ (bạn đọc /n/): nâng cuống lưỡi chạm vòm mềm, để hơi thoát qua mũi."
                elif ep == "æ" and ap in ("e", "ɑː", "ʌ"):
                    line = f"- /æ/ (bạn đọc /{ap}/): hạ hàm sâu, kéo rộng khóe miệng."
                elif ep in ("iː", "uː", "ɔː", "ɑː", "ɜː") and ap in ("ɪ", "ʊ", "ɒ", "ʌ", "ə"):
                    line = f"- /{ep}/ (bạn đọc /{ap}/): nguyên âm dài — kéo dài hơn và giữ cơ miệng căng."
                elif ep in ("p", "t", "k") and ap in ("b", "d", "g"):
                    line = f"- /{ep}/ (bạn đọc /{ap}/): âm vô thanh — bật hơi mạnh, cổ họng không rung."
                elif ep in ("b", "d", "g") and ap in ("p", "t", "k"):
                    line = f"- /{ep}/ (bạn đọc /{ap}/): âm hữu thanh — rung dây thanh khi phát âm."
                else:
                    line = f"- /{ep}/ (bạn đọc /{ap}/): nghe lại mẫu, chỉnh vị trí lưỡi và độ mở môi."
            elif error_type == "stress_error":
                line = f"- Trọng âm rơi vào /{ep}/ — nói to, cao và dài hơn ở âm tiết này."
            elif error_type == "insertion":
                if ap == "s":
                    line = "- Thừa âm /s/ — ngắt âm gọn theo phiên âm chuẩn."
                else:
                    line = f"- Thừa âm /{ap}/ — tránh chèn thêm âm đệm."
            else:
                continue

            feedback_lines.append(line)

        if len(feedback_lines) >= MAX_ITEMS:
            break

    return "\n".join(feedback_lines)