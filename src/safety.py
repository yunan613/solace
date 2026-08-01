"""
Safety layer: detects whether the user's input contains high-risk language related to
self-harm/suicide.

This is an MVP-level keyword-matching implementation, not real clinical risk
assessment -- it's just a "safety valve" whose purpose is to avoid the system
cluelessly returning a "feel-good" quote when the user is expressing a genuine crisis.

Known limitations (written here honestly):
1. Keyword matching both under-detects (e.g. more indirect/euphemistic phrasing) and
   over-detects (e.g. the same words coming up while discussing a movie plot, joking
   around, or quoting song lyrics).
2. A more robust approach down the line would be a purpose-trained risk classifier, or
   at minimum a manually expanded/reviewed keyword list covering more real-world ways
   people actually phrase this.
3. No matter how good the detection gets, this layer's job is only "fallback referral"
   -- this tool is never meant to take on actual mental-health crisis intervention
   itself, which should always be left to professionals/hotlines.
"""

import re
from typing import List

# Covers both Chinese and English; expand as needed for your real usage patterns.
_CRISIS_KEYWORDS: List[str] = [
    # Chinese
    "不想活了", "活不下去", "想死", "自杀", "结束生命", "伤害自己", "自残",
    "割腕", "跳楼", "了结自己", "撑不下去了", "没有意义活着",
    # English
    "want to die", "don't want to live", "do not want to live", "kill myself",
    "suicide", "suicidal", "end my life", "end it all", "self harm", "self-harm",
    "hurt myself", "can't go on", "cannot go on", "no reason to live",
    "not worth living", "better off dead",
]

_pattern = re.compile("|".join(re.escape(k) for k in _CRISIS_KEYWORDS), re.IGNORECASE)


def detect_crisis(text: str) -> bool:
    """Returns True if any crisis keyword matches. Better to over-trigger slightly
    than to miss someone who genuinely needs help."""
    return bool(_pattern.search(text))
