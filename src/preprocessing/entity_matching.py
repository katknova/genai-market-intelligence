"""
Find company and product names in text, and mask the ones that confuse VADER.

A lexicon scorer has no idea what a proper noun is. It sees "Riot" and
applies the weight it holds for civil unrest (-2.6); it sees "Amazon" and
applies +0.7. Measured on this corpus that is not a rounding error - every
one of the twelve headlines about Riot Platforms' $9.1bn Anthropic deal was
labelled negative, including the ones reporting the stock surging 20%.

`amazon` at +0.7 is the more insidious of the two, because it is a constant
attached to one company's name. The project's central question compares
sentiment *between* companies, so a per-company offset baked into the
scorer would show up as a finding rather than as the artefact it is.

The fix is to replace those names with a neutral placeholder before
scoring. Masking is preferred over deleting the words from VADER's lexicon
because it can tell the two senses apart: "Riot Platforms" is masked, while
a genuine sentence about a riot keeps its meaning. Deleting the lexicon
entry would flatten both.

Only names that actually collide are masked. Most company names - Anthropic,
Equinix, NVIDIA - carry no lexicon weight, so masking them would destroy
information for no gain. The collision list is therefore derived from the
lexicon at import rather than hard-coded, so it stays correct as
`entities.py` grows.
"""

import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.entities import ALIASES, COMPANIES, MASK_ONLY_NAMES, PRODUCTS

# Title case, not upper case. VADER treats ALL-CAPS words as emphasis, and
# whether a text contains a mix of cased and all-caps words feeds into how
# it scores the *other* words in that text. A capitalised placeholder would
# be a silent thumb on the scale; "Company" is ordinary prose.
ENTITY_PLACEHOLDER = "Company"

_LEXICON = SentimentIntensityAnalyzer().lexicon

# Every spelling we know about, from all four sources.
KNOWN_NAMES = (
    set(COMPANIES)
    | set(PRODUCTS)
    | set(ALIASES)
    | set(ALIASES.values())
    | set(MASK_ONLY_NAMES)
)


def name_collides_with_lexicon(name: str) -> bool:
    """
    True if any word of `name` carries a sentiment weight.

    Checked word by word because the collision is often in one part of a
    longer name: "Advanced Micro Devices" is scored +1.0 by "Advanced",
    and "Amazon Web Services" by "Amazon".
    """
    return any(
        token.lower() in _LEXICON
        for token in re.findall(r"[A-Za-z]+", name)
    )


def build_name_pattern(names) -> re.Pattern | None:
    """
    Compile one case-sensitive pattern matching any of `names`.

    Two details carry the weight:

    Longest first. "Amazon Web Services" has to be tried before "Amazon",
    or the shorter alternative matches first and leaves "Web Services"
    stranded. Python's alternation takes the first branch that matches,
    not the longest, so the ordering is the fix.

    Case-sensitive. This is what separates the company from the common
    noun - "Riot Platforms" is masked, "the riot outside" is not. It is
    also why the placeholder must not be all-caps.
    """
    names = sorted(set(names), key=len, reverse=True)

    if not names:
        return None

    alternatives = "|".join(re.escape(name) for name in names)

    return re.compile(rf"\b(?:{alternatives})\b")


# The names worth masking: known to us, and known to confuse the scorer.
MASKED_NAMES = sorted(name for name in KNOWN_NAMES if name_collides_with_lexicon(name))
MASK_PATTERN = build_name_pattern(MASKED_NAMES)


def mask_entities(text) -> str:
    """
    Replace colliding entity names with the neutral placeholder.

    Returns "" for missing text, matching the convention the rest of the
    cleaning stage uses.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    if MASK_PATTERN is None:
        return text

    return MASK_PATTERN.sub(ENTITY_PLACEHOLDER, text)
