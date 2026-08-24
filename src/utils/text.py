"""
Small text helpers shared by more than one pipeline stage.
"""

import re

# Google News appends " - Publisher Name" to every headline it returns:
#     "Microsoft moves to limit AI use by its employees - Computerworld"
#
# Reading the pattern piece by piece:
#   \s+          one or more spaces
#   [-|]         a hyphen or a pipe (publishers use both)
#   \s+          one or more spaces
#   [^-|]{2,40}  2 to 40 characters that are NOT a hyphen or pipe
#   $            anchored to the end of the string
#
# The [^-|] part: it forces the match to start at the LAST
# hyphen, so only the final segment is treated as the publisher.
PUBLISHER_SUFFIX = re.compile(r"\s+[-|]\s+[^-|]{2,40}$")

# Split on the whitespace that FOLLOWS sentence-ending punctuation, so the
# punctuation stays attached to the sentence it ends. Lookbehind rather
# than a capturing split keeps the pieces clean.
#
# Used by two stages that need the same boundaries: clean_text.py drops
# whole sentences of publisher furniture, and the sentiment scorer measures
# each sentence separately. If the two disagreed about where a sentence
# ends, they would be working on different text.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Typographic characters that publishers use and a plain-text analysis does
# not want.
QUOTE_REPLACEMENTS = {
    "‘": "'",   # ' left single quote
    "’": "'",   # ' right single quote
    "‚": "'",   # ‚ low single quote
    "“": '"',   # " left double quote
    "”": '"',   # " right double quote
    "„": '"',   # „ low double quote
    "–": "-",   # – en dash
    "—": "-",   # — em dash
    "…": "...",  # … ellipsis
    " ": " ",   # non-breaking space
    "​": "",    # zero-width space
}

# Build one compiled pattern that matches ANY of the characters above.
# re.escape protects characters that have a special meaning in regex.
_QUOTE_PATTERN = re.compile("|".join(re.escape(k) for k in QUOTE_REPLACEMENTS))


def strip_publisher_suffix(title: str) -> str:
    """
    Remove the " - Publisher Name" that Google News adds to headlines.

    Returns the title unchanged if there is no such suffix, so it is safe
    to call on NewsAPI titles too - they usually have no publisher tail.
    """
    if not isinstance(title, str):
        return ""

    return PUBLISHER_SUFFIX.sub("", title.strip()).strip()


def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences, dropping any that are empty or whitespace.

    Punctuation-based rather than model-based, which is enough here: the
    bodies have already been through `trafilatura` and whitespace
    flattening, so what arrives is ordinary prose on a single line.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def as_search_phrase(term: str) -> str:
    """
    Wrap a search term in double quotes so the API matches it as a phrase.

    Both NewsAPI and Google News treat an unquoted multi-word query
    loosely, and the cost of that was measured rather than guessed: of the
    751 articles collected under `Data Centre`, only 35% contained the
    phrase at all. The rest matched on `centre` alone - a typhoon's centre,
    the Indian government ("the Centre"), and things taking centre stage.
    Hand-labelling put that query at 86% off topic.

    Quoting is applied to single-word terms too. It changes nothing for
    them, and a rule with no exceptions is one nobody has to remember.

    The quotes go INSIDE the value the API receives, so for Google News
    they still need URL-encoding afterwards - this returns the raw phrase,
    not an encoded one.
    """
    if not isinstance(term, str):
        return ""

    # A term that already carries quotes is passed through untouched, so
    # that a future entry like `"AI chip" OR "AI accelerator"` can opt out
    # of this helper without being double-quoted into nonsense.
    stripped = term.strip()
    if '"' in stripped:
        return stripped

    return f'"{stripped}"'


def normalize_quotes(text: str) -> str:
    """
    Replace curly quotes, long dashes and exotic spaces with plain ASCII.
    """
    if not isinstance(text, str):
        return ""

    return _QUOTE_PATTERN.sub(lambda m: QUOTE_REPLACEMENTS[m.group()], text)
