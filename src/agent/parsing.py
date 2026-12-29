"""Rule-based preference extraction used by the stub provider."""

from __future__ import annotations

import re

from src.retrieval.taxonomy import (
    ALL_PLACES,
    ALL_SKILLS,
    LOCATION_ALIASES,
    ROLE_FAMILIES,
    SKILL_ALIASES,
)
from src.retrieval.text import tokenize

from .schemas import PreferencePatch, Preferences

# Everyday words: only count as skills when written with their proper capitals.
_CASED_SKILLS = {"Go", "R", "C", "Combine", "Excel"}
_NEGATION = re.compile(
    r"\b(?:no|not|without|except|excluding|avoid|drop|remove|don't want|dont want)"
    r"\s+(?:[\w+#]+\s+){0,2}$", re.IGNORECASE)
_ON_SITE = re.compile(
    r"\b(?:on-?site|in[- ]office|in[- ]person|(?:not|no|non)[- ]remote)\b", re.IGNORECASE)
_REMOTE = re.compile(r"\b(?:remote(?:ly)?|wfh|work(?:ing)? from home)\b", re.IGNORECASE)
_REMOTE_EITHER = re.compile(
    r"\bremote or (?:on-?site|in[- ]office)\b|\b(?:on-?site|in[- ]office) or remote\b"
    r"|\bremote (?:doesn't|does not) matter\b", re.IGNORECASE)
_ANYWHERE = re.compile(
    r"\banywhere\b|\bany (?:location|city|country)\b|\blocation (?:doesn't|does not) matter\b",
    re.IGNORECASE)
_ANY_SALARY = re.compile(
    r"\bany salary\b|\bsalary (?:doesn't|does not) matter\b|\b(?:ignore|forget) (?:the )?salary\b",
    re.IGNORECASE)
_RESET = re.compile(r"\b(?:start over|start again|reset|forget everything)\b", re.IGNORECASE)
_ADDITIVE = re.compile(r"\b(?:also|as well|too|add)\b", re.IGNORECASE)
_MONEY = re.compile(
    r"(?<![\w.,])(?P<cur>[$€£₹])?\s?(?P<low>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?P<k1>k\b)?"
    r"(?:\s?(?:-|–|to)\s?\$?(?P<high>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?P<k2>k\b)?)?"
    r"(?!\s?(?:lpa|lakh|years?|yrs?|%|eur|gbp|inr))", re.IGNORECASE)
_CEILING = re.compile(r"\b(?:under|below|less than|up to|max(?:imum)?(?: of)?)\s*$", re.IGNORECASE)
_FILLER = frozenset(
    "actually also any anything anywhere show find want need look looking search seeking get give "
    "please job jobs role roles position positions work working opening opportunity opportunitie "
    "vacancy career hire hiring me i'm im i'd like would could can some something somewhere there "
    "about do doe did not no only just make now instead but so than then more le least most "
    "minimum min max over above under below pay paying paid salary k usd per year annual annually "
    "remote remotely onsite on-site site office home wfh hi hello hey thank thanks ok okay great "
    "yes yeah start reset forget everything without except excluding avoid drop remove don't dont "
    "don t m d s ll re ve you're let start again company based located near good best new other "
    "what which how where when if must should using use experience know well too add prefer "
    "preferably ideally matter doesn't doesn location city country help".split()
)

_ROLE_PHRASES: dict[str, str] = {}
for _family in ROLE_FAMILIES:
    for _title in _family.titles:
        _ROLE_PHRASES.setdefault(_title.lower(), _title)
    for _alias in _family.aliases:
        _ROLE_PHRASES.setdefault(_alias, _family.titles[0])
_PLACE_PHRASES = {p.lower(): p for p in ALL_PLACES} | LOCATION_ALIASES
_SKILL_PHRASES = {s.lower(): s for s in ALL_SKILLS if s not in _CASED_SKILLS} | SKILL_ALIASES


def _pattern(phrases, plural: bool = False) -> re.Pattern[str]:
    options = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"(?<![\w+#.])(?:{options}){'s?' if plural else ''}(?![\w+#])")


_ROLE_RE = _pattern(_ROLE_PHRASES, plural=True)
_PLACE_RE = _pattern(_PLACE_PHRASES)
_SKILL_RE = _pattern(_SKILL_PHRASES)
# Not at the start of a sentence, where "Go" is usually a verb.
_CASED_RE = re.compile(r"(?<=[\w,/:] )(?:Go|R|C|Combine|Excel)(?![\w+#])")


def _scan(pattern, text: str, original: str) -> tuple[list[str], list[str], str]:
    """Return (wanted, negated, text with every match blanked out)."""
    wanted, negated = [], []
    for match in pattern.finditer(text):
        target = negated if _NEGATION.search(original[: match.start()]) else wanted
        target.append(match.group())
    return wanted, negated, pattern.sub(lambda m: " " * len(m.group()), text)


def _role(phrase: str) -> str:
    return _ROLE_PHRASES.get(phrase) or _ROLE_PHRASES[phrase[:-1]]


def _salary(text: str) -> int | None:
    for match in _MONEY.finditer(text):
        if match["cur"] not in (None, "$") or _CEILING.search(text[: match.start()]):
            continue
        in_thousands = bool(match["k1"] or match["k2"])
        value = float(match["low"].replace(",", ""))
        amount = int(value * 1000) if in_thousands and value < 1000 else int(value)
        if match["low"] == "401" and match["k1"]:
            continue
        if 10_000 <= amount <= 10_000_000:
            return amount
    return None


def parse_message(text: str, current: Preferences | None = None) -> tuple[PreferencePatch, str]:
    """Extract a preference patch and the leftover content words of a message."""
    current = current or Preferences()
    # Same-length lowercase copy, so spans line up with the original.
    lowered = "".join(c.lower() if len(c.lower()) == 1 else c for c in text).replace("’", "'")

    roles, _, rest = _scan(_ROLE_RE, lowered, lowered)
    places, bad_places, rest = _scan(_PLACE_RE, rest, lowered)
    if re.search(r"\b(?:US|U\.S\.)(?!\w)", text) and "u.s." not in places:
        places.append("usa")
    skills, bad_skills, rest = _scan(_SKILL_RE, rest, lowered)
    for match in _CASED_RE.finditer(text):
        if rest[match.start()] == " ":  # already consumed by a longer phrase
            continue
        target = bad_skills if _NEGATION.search(lowered[: match.start()]) else skills
        target.append(match.group())
        rest = rest[: match.start()] + " " * len(match.group()) + rest[match.end():]

    clear: list[str] = []
    if _RESET.search(text):
        clear = ["roles", "skills", "locations", "remote", "min_salary"]
    remote = None
    if _REMOTE_EITHER.search(text):
        clear.append("remote")
    elif _ON_SITE.search(text):
        remote = False
    elif _REMOTE.search(text):
        remote = True
    locations = [_place(p) for p in places]
    if locations and _ADDITIVE.search(text):
        locations = [*current.locations, *locations]
    excluded = {_place(p) for p in bad_places}
    if not locations and excluded & set(current.locations):
        locations = [p for p in current.locations if p not in excluded]
        if not locations:
            clear.append("locations")
    if _ANYWHERE.search(text) and not places:
        clear.append("locations")
    if _ANY_SALARY.search(text):
        clear.append("min_salary")

    patch = PreferencePatch(
        clear=list(dict.fromkeys(clear)),
        roles=list(dict.fromkeys(map(_role, roles))) or None,
        add_skills=list(dict.fromkeys(_SKILL_PHRASES.get(s, s) for s in skills)),
        remove_skills=list(dict.fromkeys(_SKILL_PHRASES.get(s, s) for s in bad_skills)),
        locations=list(dict.fromkeys(locations)) or None,
        remote=remote,
        min_salary=_salary(lowered),
    )
    leftover = [
        t for t in tokenize(rest)
        if t not in _FILLER and not t[0].isdigit() and (len(t) > 1)
    ]
    return patch, " ".join(leftover)


def _place(phrase: str) -> str:
    return _PLACE_PHRASES[phrase]
