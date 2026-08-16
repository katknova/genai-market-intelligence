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
    FIGURES_DIR,
    TABLES_DIR,
    EXPORTS_DIR,
    LOGS_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)