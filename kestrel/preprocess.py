"""Text cleaning and label canonicalisation for Kestrel service requests.

Everything here is deterministic and dependency-free so the service and the
training script clean text in exactly the same way.
"""
from __future__ import annotations

import re
import unicodedata

# Teams renamed on 15 Jan 2026 (ops-policy s.5). Responsibilities unchanged,
# so old and new names are the same queue. We always emit the current name.
RENAMES = {
    "Installations": "Installs & Demo",
    "Consumables": "Filters & Consumables",
}
TEAMS = [
    "Repairs",
    "Installs & Demo",
    "Filters & Consumables",
    "Billing",
    "Returns & Replacement",
    "Warranty Claims",
    "Product Advice",
]


def canon_team(name: str) -> str:
    return RENAMES.get(name, name)


def fix_mojibake(s: str) -> str:
    """Undo UTF-8 text that was decoded as Windows-1252 (legacy Zoho export).

    Some rows are double-encoded, so try up to three rounds.
    """
    for _ in range(3):
        if not re.search(r"[Â-ô][\u0080-¿Œ-™]", s):
            break
        try:
            s = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
    return s


def to_ascii(s: str) -> str:
    s = fix_mojibake(s)
    s = s.replace("…", "...").replace("–", "-").replace("—", "-")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.encode("ascii", "ignore").decode()


_ID = re.compile(r"\b(?:ko|sr)\d+\b")
_PRODUCT = re.compile(
    r"\b(air fryer|fryer|ceiling fan|fan|induction cooktop|cooktop|water purifier|"
    r"purifier|robot vacuum|vacuum|mixer grinder|mixer|room heater|heater|machine|appliance)\b"
)
_NON_WORD = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def clean_text(raw: str) -> str:
    """Lower-cased ASCII text with order/registration numbers removed.

    Product names are replaced by a PRODUCT token: the team depends on what the
    customer wants, not which appliance it is (product_family is a separate
    feature). Greetings and sign-offs are left in; the model learns they carry
    no signal, and dropping them by hand risks dropping words that do.
    """
    s = to_ascii(raw or "").lower()
    s = _ID.sub(" ", s)
    s = _PRODUCT.sub(" product ", s)
    s = _NON_WORD.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


# Messages that ask for contact but never say what is wrong. In 18 months of
# history these end up spread across all seven teams (the biggest share, Repairs,
# is ~21%), so nobody can route them without asking (Meenal's email). We still
# return the likeliest team but flag them "check on pickup".
_FILLER = re.compile(
    r"\b(sir|madam|hi|hello team|hello|namaste|good morning|good evening|good afternoon|urgent|"
    r"pls help|please help|thanks|thank you|asap|very disappointed|kindly resolve|kindly|resolve|"
    r"reg no|order|pls call back|please call back|call back|call me|contact me|dear team|my|the|a)\b"
)
_VAGUE_CORE = re.compile(
    # applied after _FILLER, so "my", "call back", "contact me" are already gone
    r"\b(service request for|someone|about|regarding|complaint|issue with|query|not happy with|"
    r"need help with|help with|help|problem|please|need|product)\b"
)


def is_vague(cleaned: str) -> bool:
    """True when nothing but greetings, sign-offs and 'contact me' phrases is left."""
    rest = _FILLER.sub(" ", cleaned)
    rest = _VAGUE_CORE.sub(" ", rest)
    rest = _PAID_ONLY.sub(" ", rest)
    rest = re.sub(r"\bpls\b", " ", rest)
    return not rest.strip()


# "I have paid" phrases that add nothing to an otherwise vague message.
_PAID_ONLY = re.compile(
    r"\b(already paid in full|paid in full|paid on upi|paid by emi|paid by card|payment done|"
    r"i paid extra for this|paid extra|already paid|paid|on|upi|by|emi|card)\b"
)


PAYMENT_MENTION = re.compile(
    r"\b(paid|payment|upi|emi|already paid|paid extra|paid in full|card)\b"
)
