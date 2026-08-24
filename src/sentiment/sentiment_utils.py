"""
The sentiment scoring itself: text in, numbers out.

Nothing here opens a file, touches a DataFrame or prints. That belongs to
`vader_analysis.py`, which is the pipeline stage; this module is the piece
it calls, in the same way `utils/text.py` supports `clean_text.py`.

Keeping the split means the neutral band lives in exactly one place. The
headline score and the body score both come through `label_compound`, so
they cannot drift into measuring subtly different things - and the band's
behaviour at its edges can be tested with a one-line assertion instead of
a CSV.

A note on what VADER is, because it shapes what the numbers mean. It is a
*lexicon* scorer: every word carries a hand-assigned sentiment weight, and
the compound score sums them with adjustments for negation ("not good"),
intensifiers ("very good"), punctuation and capitals. It does not read
context. "Nvidia shares plunge" scores negative because "plunge" is a
negative word, which is right; "AI startup kills the competition" also
scores negative, which is not. That weakness is measured rather than
assumed - see the probe in the stage's summary.
"""

import math
import statistics

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.settings import SENTIMENT_NEUTRAL_THRESHOLD
from src.utils.text import split_sentences

# One analyser, built once at import. Constructing it parses the ~7,500
# entry lexicon from disk, so building one per row would dominate the
# stage's runtime. It holds no per-call state, so sharing it is safe.
_ANALYZER = SentimentIntensityAnalyzer()

# The four numbers VADER returns, in the order they are reported.
# neg/neu/pos are the proportion of the text falling in each category and
# sum to 1; compound is the normalised aggregate, -1 to +1.
SCORE_COMPONENTS = ("neg", "neu", "pos", "compound")

POSITIVE = "positive"
NEUTRAL = "neutral"
NEGATIVE = "negative"


def score_text(text: str | None) -> dict[str, float]:
    """
    Score one piece of text, returning VADER's four components.

    Text that is missing or blank returns NaN for every component rather
    than zero. This matters more than it looks: 0.0 is a real VADER output
    meaning "genuinely neutral", so using it for "not scored" would make
    unscored rows indistinguishable from neutral ones - and roughly half
    this corpus has no body text to score.
    """
    if not isinstance(text, str) or not text.strip():
        return {component: math.nan for component in SCORE_COMPONENTS}

    scores = _ANALYZER.polarity_scores(text)

    return {component: scores[component] for component in SCORE_COMPONENTS}



# The components `score_long_text` returns, beyond the four above.
LONG_TEXT_COMPONENTS = ("sentences", "pos_share", "neg_share")


def score_long_text(text: str | None) -> dict[str, float]:
    """
    Score a multi-sentence body by scoring each sentence and averaging.

    Scoring a whole article in one call does not work, and the failure is
    quiet rather than obvious. VADER's compound score is a *sum* of word
    weights squashed into -1..+1, so the more words there are, the harder
    it pins to an extreme. Measured on this corpus, scoring bodies whole
    put 51% of articles above 0.99 in absolute value and a median at
    0.989 - it had stopped measuring sentiment and started measuring
    length. Every length band came out the same, because even the
    shortest bodies here run past 300 words.

    A sentence is the unit VADER was built for, so each one is scored on
    its own and the article's score is the mean of its sentences. Long and
    short articles then land on the same scale and can be compared.

    Two extra numbers come free and are worth keeping, because a mean
    hides shape: `pos_share` and `neg_share` are the proportion of
    sentences falling each side of the neutral band. An article that is
    evenly mild and one that swings between praise and attack can share a
    mean of zero; these tell them apart.
    """
    sentences = split_sentences(text)

    if not sentences:
        return {
            component: math.nan
            for component in SCORE_COMPONENTS + LONG_TEXT_COMPONENTS
        }

    scored = [_ANALYZER.polarity_scores(sentence) for sentence in sentences]

    # Centre 0 here, deliberately. These are individual sentence scores -
    # exactly the single-text case VADER's +/-0.05 was calibrated for. The
    # +0.15 body centre applies to the *mean* of them, not to each one.
    labels = [label_compound(s["compound"]) for s in scored]

    result = {
        component: statistics.fmean(s[component] for s in scored)
        for component in SCORE_COMPONENTS
    }

    result["sentences"] = float(len(sentences))
    result["pos_share"] = labels.count(POSITIVE) / len(labels)
    result["neg_share"] = labels.count(NEGATIVE) / len(labels)

    return result


def label_compound(compound: float | None, centre: float = 0.0) -> str | None:
    """
    Turn a compound score into positive / neutral / negative.

    The band has a fixed width of `SENTIMENT_NEUTRAL_THRESHOLD` either
    side of `centre`, and its edges belong to the outer classes: a score
    exactly at `centre + 0.05` is positive. With centre 0 that is the
    convention VADER's authors document, so title labels mean the same
    thing they do in the wider literature.

    `centre` exists because the two columns are not on the same footing.
    A title is one short piece of text scored the way VADER was designed
    to score it, and sits on zero. A body score is a mean of ~34 sentence
    scores drawn from prose whose vocabulary leans mildly positive, and
    sits on about +0.15 - see BODY_SENTIMENT_CENTRE for the evidence and
    the caveats. Judging both against zero would not be consistency; it
    would be applying one column's calibration to another column.

    Width deliberately does NOT move with the centre. Widening the band
    was tested and rejected: at +/-0.25 only 0.8% of articles came out
    negative, erasing the class the research questions care most about.
    The problem was never the width.

    An unscored row (NaN) returns None, so it stays distinguishable from
    a row genuinely scored as neutral.
    """
    if compound is None or not isinstance(compound, (int, float)) or math.isnan(compound):
        return None

    if compound >= centre + SENTIMENT_NEUTRAL_THRESHOLD:
        return POSITIVE

    if compound <= centre - SENTIMENT_NEUTRAL_THRESHOLD:
        return NEGATIVE

    return NEUTRAL
