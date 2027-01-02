from src.pronunciation import (
    build_aligned_actual_ipa,
    fuse_dtw_with_gop,
    generate_rule_feedback,
)


def test_fuse_dtw_with_gop_accepts_close_and_keeps_bad():
    dtw = [
        {"phoneme_expected": "θ", "phoneme_actual": "s", "is_correct": False, "error_type": "substitution"},
        {"phoneme_expected": "ɪ", "phoneme_actual": "ɪ", "is_correct": True, "error_type": "correct"},
        {"phoneme_expected": "ŋ", "phoneme_actual": "n", "is_correct": False, "error_type": "substitution"},
        {"phoneme_expected": "k", "phoneme_actual": None, "is_correct": False, "error_type": "deletion"},
    ]
    gop = [
        {"phoneme": "θ", "gop": -0.3, "competitor": "s"},
        {"phoneme": "ɪ", "gop": -0.1, "competitor": "ɪ"},
        {"phoneme": "ŋ", "gop": -4.0, "competitor": "n"},
        {"phoneme": "k", "gop": -0.5, "competitor": "k"},
    ]

    fused = fuse_dtw_with_gop(dtw, gop, accept_threshold=-1.5)
    assert fused[0]["is_correct"] is True
    assert fused[0]["phoneme_actual"] == "θ"
    assert fused[0]["accepted_by_gop"] is True
    assert fused[2]["is_correct"] is False
    assert fused[2]["error_type"] == "substitution"
    assert fused[3]["is_correct"] is True
    assert fused[3]["phoneme_actual"] == "k"


def test_fuse_dtw_with_gop_drops_sandwiched_insertion_and_handles_empty():
    dtw = [
        {"phoneme_expected": "k", "phoneme_actual": "k", "is_correct": True, "error_type": "correct"},
        {"phoneme_expected": None, "phoneme_actual": "ə", "is_correct": False, "error_type": "insertion"},
        {"phoneme_expected": "t", "phoneme_actual": "d", "is_correct": False, "error_type": "substitution"},
    ]
    assert fuse_dtw_with_gop(dtw, []) == dtw

    gop = [
        {"phoneme": "k", "gop": -0.2, "competitor": "k"},
        {"phoneme": "t", "gop": -0.4, "competitor": "t"},
    ]
    fused = fuse_dtw_with_gop(dtw, gop, accept_threshold=-1.5)
    assert len(fused) == 2
    assert build_aligned_actual_ipa(fused) == "kt"


def test_generate_rule_feedback_is_concise_and_covers_th_and_ng():
    results = [
        {"error_type": "substitution", "phoneme_expected": "θ", "phoneme_actual": "f"},
        {"error_type": "substitution", "phoneme_expected": "ŋ", "phoneme_actual": "n"},
        {"error_type": "deletion", "phoneme_expected": "t", "phoneme_actual": None},
        {"error_type": "substitution", "phoneme_expected": "ʃ", "phoneme_actual": "s"},
        {"error_type": "insertion", "phoneme_expected": None, "phoneme_actual": "s"},
    ]
    text = generate_rule_feedback({}, results)
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 3
    assert all(line.startswith("- ") for line in lines)
    assert "Phát hiện" not in text
    assert "đầu lưỡi" in text
    assert "cuống lưỡi" in text


def test_wrong_word_guard_caps_overall_score():
    from unittest.mock import patch
    from src.pronunciation_analysis import ComponentResult, scorer

    mock_ipa = {
        "actual_ipa": "kamftəbol",
        "expected_ipa": "vˈɛdʒɪɾəbəl",
        "phoneme_gop": [],
        "phoneme_timestamps": [],
        "word_timestamps": [],
        "audio_duration": 0.8,
    }
    mock_stress = ComponentResult(
        name="word_stress",
        score=100,
        details=[],
        feedback="ok",
        available=True,
    )
    with (
        patch("src.pronunciation_analysis.scorer.grade_pronunciation_advanced", return_value=mock_ipa),
        patch("src.pronunciation_analysis.scorer.word_stress.analyze", return_value=mock_stress),
    ):
        res = scorer.run_full_assessment("dummy.wav", "vegetable", target_type="word", accent="US")

    assert res.component_scores["individual_sounds"] < 50
    assert res.overall_score <= res.component_scores["individual_sounds"] + 10
