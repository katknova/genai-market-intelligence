# src/settings.py

from pathlib import Path
import os

from dotenv import load_dotenv

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]   # project root
DATA_DIR = BASE_DIR / "data"

# One folder per stage of the pipeline, so a folder's name tells you how far
# through the process its contents are. Previously "processed" held scraped,
# deduplicated AND cleaned files at once, which meant working out which of a
# dozen files was the current one every time.
#
#   article_sources -> exactly as the collectors received it
#   scraped         -> full text fetched, then duplicates flagged
#   processed       -> cleaned and ready for analysis
#
# Deliberately NOT called "raw": in data work that word means untouched, and
# only article_sources qualifies.
ARTICLE_SOURCES_DIR = DATA_DIR / "article_sources"
SCRAPED_DIR = DATA_DIR / "scraped"
PROCESSED_DIR = DATA_DIR / "processed"

# Sentiment scores are not the article corpus at a further stage of
# preparation - they are a new measurement taken from it, the first output
# of the project that is a finding rather than an input. They get their own
# folder so that distinction stays visible in the file tree.
SENTIMENT_DIR = DATA_DIR / "sentiment"

LOGS_DIR = BASE_DIR / "logs"

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
EXPORTS_DIR = OUTPUTS_DIR / "exports"

DOCS_DIR = BASE_DIR / "docs"
SRC_DIR = BASE_DIR / "src"

# -------------------------------------------------------------------
# Environment variables
# -------------------------------------------------------------------
load_dotenv(BASE_DIR / ".env")

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

if not NEWSAPI_KEY:
    raise ValueError(
        "NEWSAPI_KEY not found. Add it to your .env file as NEWSAPI_KEY=your_key_here"
    )

# -------------------------------------------------------------------
# API settings
# -------------------------------------------------------------------
NEWSAPI_BASE_URL = "https://newsapi.org/v2/everything"
NEWSAPI_LANGUAGE = "en"
NEWSAPI_SORT_BY = "publishedAt"
NEWSAPI_PAGE_SIZE = 100  # max allowed by NewsAPI

GOOGLE_NEWS_RSS_BASE_URL = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)

REQUEST_TIMEOUT = 30  # seconds

# -------------------------------------------------------------------
# Pipeline settings
# -------------------------------------------------------------------
DEFAULT_DAYS_BACK = 7 # days
MAX_PAGES_PER_QUERY = 1 # pages
# Article length is checked on TWO measures, and text has to satisfy both.
#
# Words are the meaningful editorial unit: a news story runs 500-800 words, a
# feature 2,000+, and past 5,000 the extractor has almost certainly grabbed a
# whole page - a live-blog or a link roundup - rather than one article. That
# is the judgement the rule is really making, so words stay the primary test.
#
# Characters are a sanity check on the same text from a different angle, and
# they catch two things words cannot:
#
#   - Dense writing. A 4,986-word press release came to 38,164 characters at
#     7.7 per word and passed the word test 14 words under the limit.
#   - Malformed extraction. Word counts come from text.split(), so text that
#     arrives without spaces would score a tiny word count and an enormous
#     character count. Words alone would call that a stub.
#
# The character bounds are the word bounds converted at the corpus's actual
# rate of ~6.4 characters per word, so they agree with the word rule on the
# ordinary case and only bite at the margins: on the current corpus they
# reclassify 6 articles out of 2,088.
#
# A useful side effect, not the reason: capping bodies at 32,000 characters
# keeps every cell under Excel's 32,767-character limit, so the saved CSV
# stays openable in a spreadsheet.
MIN_ARTICLE_WORDS = 50
MAX_ARTICLE_WORDS = 5000
MIN_ARTICLE_CHARS = 300
MAX_ARTICLE_CHARS = 32_000

# -------------------------------------------------------------------
# Sentiment settings
# -------------------------------------------------------------------
# VADER returns a "compound" score from -1 (most negative) to +1 (most
# positive). Turning that number into a positive/neutral/negative label
# needs a band around zero, and 0.05 is the threshold VADER's own authors
# publish for exactly this purpose.
#
# It is defined here, once, because two different columns use it - the
# headline score and the body score. Retyping it per column is how the two
# quietly end up measuring different things.
SENTIMENT_NEUTRAL_THRESHOLD = 0.05

# Where the neutral band sits for BODY scores - the centre, not the width.
#
# Titles are centred on zero, as VADER intends. Bodies are not: measured on
# a 4,036-row corpus the median body score is +0.150, because ordinary
# journalistic prose carries more mildly positive words ("best", "help",
# "leading", "gains") than negative ones. Judged against a band centred on
# zero, 78% of articles come out positive and only 6.6% negative, which
# says more about English than about AI coverage. Re-centred, the split is
# 35% negative / 30% neutral / 35% positive.
#
# PROVISIONAL. The constant is defensible but not yet validated:
#
#   For it - the daily medians over seven days ran 0.109 to 0.169, so the
#   offset behaves like a property of news prose rather than of the week's
#   events. That stability is what makes freezing a constant reasonable.
#
#   Against it - source medians vary far more (PRNewswire +0.321, The Next
#   Web +0.065). PRNewswire is press-release copy that genuinely IS
#   promotional, so some of that offset is real sentiment we should not be
#   subtracting. Nothing in the data separates lexicon bias from genuine
#   tone; only hand-labelled articles can.
#
# So this is a calibration awaiting evidence, and the hand-labelled sample
# is expected to move it. It is FROZEN in the meantime and must never be
# recomputed automatically from each week's data - a threshold that follows
# the corpus makes weeks incomparable, which is the whole point of the
# weekly cadence.
#
# RESOLVED 2026-08-22, then DORMANT from 2026-08-24.
#
# The 176-article sample answered it: fitting on the tuning half chose
# +0.23, which beat the incumbent by 0.017 macro F1 on the held-out half
# against a 0.02 margin. It did not clear the bar, so 0.15 stands - a
# result, not a failure to decide. See tests/validation/PRE_REGISTRATION.md.
#
# Two days later VADER left the pipeline, so nothing in a scheduled run
# reads this any more. It is kept, at its calibrated value, because
# vader_analysis.py still runs by hand and the validation scripts import
# it. Do not delete it to tidy up: re-deriving it costs 176 hand labels.
BODY_SENTIMENT_CENTRE = 0.15

# How far the weekly median may drift from BODY_SENTIMENT_CENTRE before the
# stage says so. Set at 0.05 - about 2.5x the largest day-to-day deviation
# seen when the constant was chosen - so ordinary weeks stay quiet and a
# real shift in corpus composition does not pass unnoticed.
BODY_SENTIMENT_DRIFT_TOLERANCE = 0.05

# Body sentiment is scored only for articles whose text we trust.
#
# A populated `clean_body` is NOT sufficient. `too_short` rows fell under
# the length floor, and `boilerplate` rows carry text that deduplicate.py
# identified as a navigation menu shared across several headlines - the
# extractor grabbed site furniture instead of the article. Scoring either
# would put a number on text that is not the article, which is worse than
# leaving the row unscored.
BODY_SENTIMENT_STATUSES = {"ok"}

# -------------------------------------------------------------------
# Topic relevance
# -------------------------------------------------------------------
# How many topic-vocabulary mentions per 1,000 words an article needs
# before it counts as being about this project's subject.
#
# Hand-labelling 150 articles on 2026-08-19 found 43% of the corpus was off
# topic - war coverage, weather, Indian domestic politics, gaming hardware
# deals - because the collectors were sending unquoted multi-word queries
# and NewsAPI was matching loosely. Quoting the phrases fixes the cause;
# this screens what still gets through.
#
# Set at 8.0 on the evidence:
#
#   Chosen on the 90 randomly sampled rows, where it lifted relevance from
#   57% to 85% while losing 7 of 51 genuinely relevant articles.
#
#   Held on the 60 rows drawn separately - those were selected on which
#   sentiment model disagreed about them, which has nothing to do with
#   relevance, so they are a fair holdout here. Relevance there went 55%
#   to 83%, losing 3 of 33.
#
# Density rather than a raw count, because a raw count rewards length: a
# long article about anything accumulates stray hits on "cloud" and
# "model". Density asks what the article is about.
#
# FROZEN, for the same reason as BODY_SENTIMENT_CENTRE - a screen that
# followed each week's data would make the weeks incomparable. It is also
# PROVISIONAL: it was measured on a corpus collected with the old unquoted
# queries, so the next weekly run is the first honest test of it.
TOPIC_DENSITY_THRESHOLD = 8.0

# How many days of daily scrape files make up one weekly analysis.
# The analysis is a rolling weekly recap, so older articles are deliberately
# left out rather than diluting the current picture.
SCRAPE_WINDOW_DAYS = 7 # days

# -------------------------------------------------------------------
# Project metadata
# -------------------------------------------------------------------
PROJECT_NAME = "The AI Narrative"
PROJECT_VERSION = "0.1.0"

# -------------------------------------------------------------------
# Create folders if they do not exist
# -------------------------------------------------------------------
for folder in [
    ARTICLE_SOURCES_DIR,
    SCRAPED_DIR,
    PROCESSED_DIR,
    SENTIMENT_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    EXPORTS_DIR,
    LOGS_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)