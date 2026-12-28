"""Unit tests for audio preprocessing and pronunciation analysis components."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from unittest.mock import patch

from src.audio_preprocessing import preprocess_and_save, preprocess_audio
from src.pronunciation_analysis import chunking, intonation, sentence_stress, word_stress


@pytest.fixture
def sample_wav(tmp_path):
    sr = 16000
    t = np.linspace(0, 2.2, int(sr * 2.2), endpoint=False)
    # Silence head + tone + pause + tone + silence tail
    sig = np.zeros_like(t)
    sig[int(0.4 * sr):int(1.0 * sr)] = 0.5 * np.sin(2 * np.pi * 220 * t[:int(0.6 * sr)])
    sig[int(1.3 * sr):int(1.9 * sr)] = 0.5 * np.sin(2 * np.pi * 260 * t[:int(0.6 * sr)])
    wav_path = tmp_path / "sample.wav"
    sf.write(str(wav_path), sig.astype(np.float32), sr)
    return str(wav_path)


def test_audio_preprocessing_pipeline(sample_wav, tmp_path):
    y = preprocess_audio(sample_wav, target_sr=16000, noise_reduce=True, vad_trim=True, normalize=True)
    assert isinstance(y, np.ndarray)
    assert len(y) > 0
    assert float(np.max(np.abs(y))) <= 1.0

    # Short clip skips noise reduction branch
    short_wav = tmp_path / "short.wav"
    sr = 16000
    sig = 0.4 * np.sin(2 * np.pi * 300 * np.linspace(0, 0.5, int(sr * 0.5)))
    sf.write(str(short_wav), sig.astype(np.float32), sr)
    y_short = preprocess_audio(str(short_wav), target_sr=16000, noise_reduce=True)
    assert len(y_short) > 0

    # Empty clip returns empty array
    empty_wav = tmp_path / "empty.wav"
    sf.write(str(empty_wav), np.array([], dtype=np.float32), sr)
    assert len(preprocess_audio(str(empty_wav))) == 0

    # preprocess_and_save writes valid wav file
    out_wav = tmp_path / "out.wav"
    saved = preprocess_and_save(sample_wav, str(out_wav), noise_reduce=False)
    assert saved == str(out_wav)
    assert out_wav.exists() and out_wav.stat().st_size > 100


def test_chunking_analysis(sample_wav):
    assert chunking._detect_clause_boundaries("Well, I think; yes: indeed.") == [0, 2, 3]
    assert chunking.analyze(sample_wav, "hello", target_type="word").available is False
    assert chunking.analyze(sample_wav, "Hello world", target_type="sentence").score == 100

    pauses = chunking._detect_actual_pauses(sample_wav)
    assert isinstance(pauses, list)
    assert len(pauses) >= 1

    rate = chunking._analyze_speech_rate(sample_wav, total_words=6)
    assert "wpm" in rate and "rating" in rate

    res = chunking.analyze(sample_wav, "Well, I am speaking clearly today in class.", target_type="sentence")
    assert 0 <= res.score <= 100
    assert res.name == "chunking"

    # Error handling for non-existent audio
    assert chunking._detect_actual_pauses("missing.wav") == []
    assert chunking._analyze_speech_rate("missing.wav", 5)["rating"] == "error"


def test_intonation_analysis(sample_wav):
    assert intonation._detect_expected_pattern("Are you ready?") == "rising"
    assert intonation._detect_expected_pattern("What is your name?") == "falling"
    assert intonation._detect_expected_pattern("Watch out!") == "falling"
    assert intonation._detect_expected_pattern("First of all,") == "rising"
    assert intonation._detect_expected_pattern("I like coffee.") == "falling"

    assert intonation._analyze_f0_contour([0.0, 0.0])["actual_pattern"] == "flat"
    assert intonation._analyze_f0_contour([100, 102, 105, 130, 140, 150])["actual_pattern"] == "rising"
    assert intonation._analyze_f0_contour([150, 145, 140, 105, 102, 100])["actual_pattern"] == "falling"
    assert intonation._analyze_f0_contour([120, 121, 119, 120, 121, 120])["actual_pattern"] == "flat"

    assert intonation.analyze(sample_wav, "Hello", target_type="word").available is False

    # Rising F0 on Yes/No question -> score 100
    with (
        patch.object(intonation, "_PARSELMOUTH_AVAILABLE", True),
        patch.object(intonation, "_extract_f0_peaks", return_value=[100, 105, 115, 130, 145, 160]),
    ):
        r_ok = intonation.analyze(sample_wav, "Do you like tea?", target_type="sentence")
        assert r_ok.score == 100

    # Flat F0 -> score 60
    with (
        patch.object(intonation, "_PARSELMOUTH_AVAILABLE", True),
        patch.object(intonation, "_extract_f0_peaks", return_value=[120, 120, 121, 120, 119, 120]),
    ):
        r_flat = intonation.analyze(sample_wav, "Do you like tea?", target_type="sentence")
        assert r_flat.score == 60

    # Opposite F0 -> score 30
    with (
        patch.object(intonation, "_PARSELMOUTH_AVAILABLE", True),
        patch.object(intonation, "_extract_f0_peaks", return_value=[160, 155, 140, 115, 105, 100]),
    ):
        r_opp = intonation.analyze(sample_wav, "Do you like tea?", target_type="sentence")
        assert r_opp.score == 30

    # Unavailable parselmouth
    with patch.object(intonation, "_PARSELMOUTH_AVAILABLE", False):
        assert intonation.analyze(sample_wav, "Hello world.", target_type="sentence").available is False


def test_word_and_sentence_stress(sample_wav):
    assert word_stress._split_ipa_into_words("həˈloʊ wɜːld") == ["həˈloʊ", "wɜːld"]
    assert word_stress._split_ipa_into_words("N/A") == []
    assert word_stress._count_syllables_ipa("bəˈnɑːnə") >= 2
    assert word_stress._get_stressed_syllable_index("bəˈnɑːnə") == 1
    assert word_stress._get_stressed_syllable_index("kæt") is None

    bounds = word_stress._detect_word_boundaries(sample_wav, n_words=2)
    assert len(bounds) == 2

    res_w = word_stress.analyze(sample_wav, target_text="banana", expected_ipa="bəˈnɑːnə", target_type="word")
    assert 0 <= res_w.score <= 100

    # Auto-pass monosyllabic word
    assert word_stress.analyze(sample_wav, target_text="cat", expected_ipa="kæt", target_type="word").score == 100

    # CTC timestamps word stress path
    wt_word = [
        {
            "word_idx": 0,
            "word_ipa": "bəˈnɑːnə",
            "syllables": [
                {"syllable_idx": 0, "start_sec": 0.4, "end_sec": 0.6, "is_primary_stress": False, "is_secondary_stress": False},
                {"syllable_idx": 1, "start_sec": 0.6, "end_sec": 0.9, "is_primary_stress": True, "is_secondary_stress": False},
                {"syllable_idx": 2, "start_sec": 0.9, "end_sec": 1.1, "is_primary_stress": False, "is_secondary_stress": False},
            ],
        }
    ]
    res_wc = word_stress.analyze(sample_wav, target_text="banana", expected_ipa="bəˈnɑːnə", target_type="word", word_timestamps=wt_word)
    assert 0 <= res_wc.score <= 100

    # Sentence stress positions + CTC timestamp path
    pos = sentence_stress._get_expected_stress_positions("aɪ ˈlaɪk ˈkɒfi")
    assert len(pos) == 2

    wt = [
        {
            "word_idx": 0,
            "word_ipa": "həˈloʊ",
            "syllables": [
                {"syllable_idx": 0, "start_sec": 0.4, "end_sec": 0.65, "is_primary_stress": False, "is_secondary_stress": False},
                {"syllable_idx": 1, "start_sec": 0.65, "end_sec": 0.95, "is_primary_stress": True, "is_secondary_stress": False},
            ],
        },
        {
            "word_idx": 1,
            "word_ipa": "ˈkɒfi",
            "syllables": [
                {"syllable_idx": 0, "start_sec": 1.3, "end_sec": 1.6, "is_primary_stress": True, "is_secondary_stress": False},
                {"syllable_idx": 1, "start_sec": 1.6, "end_sec": 1.85, "is_primary_stress": False, "is_secondary_stress": False},
            ],
        },
    ]
    res_s = sentence_stress.analyze(sample_wav, "həˈloʊ ˈkɒfi", target_type="sentence", word_timestamps=wt)
    assert res_s.name == "sentence_stress"
    assert 0 <= res_s.score <= 100

    # Word target skips sentence stress
    assert sentence_stress.analyze(sample_wav, "həˈloʊ", target_type="word").available is False
