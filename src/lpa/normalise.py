"""Normalisers: the part that decides whether an argument is *right* or merely *different*.

Every normaliser returns ``(value, ambiguous)``. The ambiguity flag is data, not
noise: it records that the surface form had more than one defensible reading.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
AR_INDIC = "٠١٢٣٤٥٦٧٨٩"
AR_EXT = "۰۱۲۳۴۵۶۷۸۹"

_DIGIT_MAP = {}
for seq in (BN_DIGITS, AR_INDIC, AR_EXT):
    _DIGIT_MAP.update({ord(ch): str(i) for i, ch in enumerate(seq)})

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
MONTHS.update({
    "জানুয়ারি": 1, "ফেব্রুয়ারি": 2, "মার্চ": 3, "এপ্রিল": 4, "মে": 5, "জুন": 6,
    "জুলাই": 7, "আগস্ট": 8, "সেপ্টেম্বর": 9, "অক্টোবর": 10, "নভেম্বর": 11, "ডিসেম্বর": 12,
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "مايو": 5, "يونيو": 6,
    "يوليو": 7, "أغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
})

CURRENCIES = {
    "bdt": "BDT", "taka": "BDT", "tk": "BDT", "৳": "BDT", "টাকা": "BDT",
    "cny": "CNY", "rmb": "CNY", "yuan": "CNY", "元": "CNY", "人民币": "CNY", "ইউয়ান": "CNY",
    "usd": "USD", "dollar": "USD", "dollars": "USD", "$": "USD", "ডলার": "USD", "دولار": "USD",
    "eur": "EUR", "euro": "EUR", "euros": "EUR", "€": "EUR", "ইউরো": "EUR", "يورو": "EUR",
    "sar": "SAR", "riyal": "SAR", "riyals": "SAR", "﷼": "SAR", "রিয়াল": "SAR", "ريال": "SAR",
}

_ALIAS_SOURCE = {
    "kunming": ["昆明", "কুনমিং", "كونمينغ"],
    "guangzhou": ["广州", "গুয়াংজু", "قوانغتشو"],
    "beijing": ["北京", "বেইজিং", "بكين"],
    "sanya": ["三亚", "সানইয়া", "سانيا"],
    "chengdu": ["成都", "চেংদু", "تشنغدو"],
    "xiamen": ["厦门", "শিয়ামেন", "شيامن"],
    "hangzhou": ["杭州", "হাংচৌ", "هانغتشو"],
    "shanghai": ["上海", "সাংহাই", "شنغهاي"],
    "savings": ["储蓄", "সঞ্চয়ী", "التوفير"],
    "anna": ["آنا", "আনা"],
    "li wei": ["لي وي", "লি ওয়েই"],
    "chen": ["تشن", "চেন"],
    "fatima": ["فاطمة", "ফাতিমা"],
}
ALIASES: dict[str, str] = {}
for _canonical, _forms in _ALIAS_SOURCE.items():
    ALIASES[_canonical] = _canonical
    for _form in _forms:
        ALIASES[_form.casefold()] = _canonical


def to_ascii_digits(text: str) -> str:
    return text.translate(_DIGIT_MAP)


def fold(text: str) -> str:
    """Case, diacritic and punctuation insensitive key."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\u0980-\u09FF\u0600-\u06FF\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Month names are looked up on the folded form, so a Bengali or Arabic month
# with combining marks matches its dictionary entry.
_MONTH_KEY = {fold(name): number for name, number in MONTHS.items()}


def normalise_entity(text: str) -> str:
    key = fold(text)
    if key in ALIASES:
        return ALIASES[key]
    stripped = key.replace(" ", "")
    if stripped in ALIASES:
        return ALIASES[stripped]
    for alias, canonical in ALIASES.items():
        if alias and alias in key:
            return canonical
    return stripped


def normalise_date(text: str) -> tuple[str | None, bool]:
    """ISO 8601, or ``(None, True)`` when the surface form is undecidable."""
    s = to_ascii_digits(str(text))
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return _iso(y, mo, d), False

    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", s)
    if m:
        y, mo, d = map(int, m.groups())
        return _iso(y, mo, d), False

    # Month words may contain combining marks (Bengali virama, Arabic hamza),
    # which are not \w, so the character class is explicit about that.
    m = re.search(r"(\d{1,2})\s+([^\W\d_][^\s\d]*)\s+(\d{4})", s, re.UNICODE)
    if m:
        day, month_word, year = int(m.group(1)), fold(m.group(2)), int(m.group(3))
        month = _MONTH_KEY.get(month_word)
        if month:
            return _iso(year, month, day), False

    m = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})", s)
    if m:
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12 and b <= 12:
            return _iso(year, b, a), False
        if b > 12 and a <= 12:
            return _iso(year, a, b), False
        return None, True  # dd/mm and mm/dd both plausible

    return None, False


def _iso(y: int, mo: int, d: int) -> str | None:
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def normalise_time(text: str) -> tuple[str | None, bool]:
    s = to_ascii_digits(str(text))
    m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{2})", s)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h < 24 and 0 <= mi < 60:
            return f"{h:02d}:{mi:02d}", False
    m = re.search(r"(\d{1,2})\s*点\s*(\d{1,2})?\s*分?", s)
    if m:
        h = int(m.group(1))
        mi = int(m.group(2) or 0)
        if ("下午" in s or "晚上" in s) and h < 12:
            h += 12
        return f"{h:02d}:{mi:02d}", False
    return None, False


def normalise_amount(text) -> tuple[float | None, bool]:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text), False
    s = to_ascii_digits(str(text)).replace(",", "")
    scale = 1.0
    low = s.casefold()
    for word, factor in (("crore", 1e7), ("কোটি", 1e7), ("lakh", 1e5), ("লাখ", 1e5),
                         ("million", 1e6), ("مليون", 1e6), ("billion", 1e9),
                         ("thousand", 1e3), ("ألف", 1e3), ("亿", 1e8), ("万", 1e4)):
        if word in low:
            scale = factor
            s = s.replace(word, " ")
            break
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None, False
    return float(m.group()) * scale, False


def normalise_currency(text) -> str | None:
    low = str(text).casefold()
    for token, code in CURRENCIES.items():
        if token in low:
            return code
    return None


def currencies_in(text: str) -> set[str]:
    low = str(text).casefold()
    return {code for token, code in CURRENCIES.items() if token in low}


def normalise_account(text) -> str:
    return re.sub(r"\D", "", to_ascii_digits(str(text)))


def normalise_bool(text) -> bool | None:
    if isinstance(text, bool):
        return text
    low = str(text).strip().casefold()
    if low in ("true", "yes", "1", "direct", "directonly"):
        return True
    if low in ("false", "no", "0", "stopover"):
        return False
    return None
