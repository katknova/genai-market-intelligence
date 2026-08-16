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


def normalize_quotes(text: str) -> str:
    """
    Replace curly quotes, long dashes and exotic spaces with plain ASCII.
    """
    if not isinstance(text, str):
        return ""

    return _QUOTE_PATTERN.sub(lambda m: QUOTE_REPLACEMENTS[m.group()], text)
