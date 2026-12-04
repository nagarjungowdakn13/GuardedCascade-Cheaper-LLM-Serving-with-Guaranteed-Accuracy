"""Answer extraction and comparison for numeric (GSM8K) and multiple-choice (MMLU, ARC) tasks.

Extractors return a *canonical* string or ``None`` if no answer could be found. A missing
answer always grades as wrong.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_NUM = r"-?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUM_RE = re.compile(_NUM)
_GSM_PATTERNS = (
    re.compile(r"####\s*(" + _NUM + ")"),
    re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}"),
    re.compile(r"answer\s*(?:is|:)\s*:?\s*(" + _NUM + ")", re.IGNORECASE),
)


def canonical_number(text: str) -> str | None:
    """'$1,234.50' → '1234.5'; '7.0' → '7'; returns None if not a number."""
    s = text.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def extract_number(text: str) -> str | None:
    """Final numeric answer: explicit markers first, else the last number in the text."""
    for pat in _GSM_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return canonical_number(matches[-1])
    nums = _NUM_RE.findall(text)
    return canonical_number(nums[-1]) if nums else None


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K gold answers end with '#### <number>'."""
    m = re.search(r"####\s*(.+)\s*$", answer_field.strip())
    if not m:
        raise ValueError(f"no '####' in GSM8K answer: {answer_field[-80:]!r}")
    num = canonical_number(m.group(1))
    if num is None:
        raise ValueError(f"unparseable GSM8K gold: {m.group(1)!r}")
    return num


def numbers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(Decimal(a) - Decimal(b)) <= Decimal("1e-6")
    except InvalidOperation:
        return False


def extract_choice(text: str, letters: str = "ABCD") -> str | None:
    """Extract a multiple-choice letter from free-form model output."""
    cls = f"[{re.escape(letters)}]"
    ci = re.IGNORECASE | re.MULTILINE
    # (pattern, flags, take_first). A leading bare letter must be uppercase and followed by
    # punctuation or end of line, so that "A cat is..." is not read as option A.
    patterns = (
        (rf"answer\s*(?:is|:)\s*:?\s*\(?({cls})\)?(?![A-Za-z])", ci, False),
        (rf"\\boxed\{{\s*({cls})\s*\}}", ci, False),
        (rf"^\s*\(?({cls})(?:[.:)]|\s*$)", re.MULTILINE, True),
        (rf"\(({cls})\)", ci, False),
    )
    for pat, flags, take_first in patterns:
        matches = re.findall(pat, text, flags=flags)
        if matches:
            letter = str(matches[0] if take_first else matches[-1]).upper()
            if letter in letters:
                return letter
    stripped = text.strip().rstrip(".").upper()
    return stripped if len(stripped) == 1 and stripped in letters else None


def extract_code(text: str) -> str:
    """Code from the last fenced block (```python … ``` or ``` … ```), else the raw text."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL)
    return blocks[-1] if blocks else text
