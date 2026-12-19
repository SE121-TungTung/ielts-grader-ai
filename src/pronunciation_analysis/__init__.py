"""
7-Component Pronunciation Analysis Package
Chuẩn IELTS Pronunciation Assessment.

Components:
    1. individual_sounds  — Phoneme-level DTW alignment (30%)
    2. word_stress        — F0 per-syllable analysis (20%)
    3. sentence_stress    — F0 peak stress mapping (15%)
    4. linking            — Connected speech rules (15%)
    5. intonation         — F0 contour shape (10%)
    6. chunking           — Pause/breath groups (5%)
    7. contracted_words   — Contraction detection (5%)
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ComponentResult:
    """Kết quả chuẩn hoá cho mỗi component."""
    name: str
    score: int  # 0-100
    details: list[dict] = field(default_factory=list)
    feedback: str = ""
    available: bool = True
    warning: Optional[str] = None
