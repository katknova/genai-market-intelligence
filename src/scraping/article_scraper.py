"""
Fetches the full text of news articles collected by the data collectors.

NewsAPI truncates the 'content' field to roughly 200 characters, which is
too little for meaningful sentiment analysis. This module visits each
article URL, extracts the main body text, and writes an enriched dataset
to data/processed.

This stage runs once a day and is deliberately incremental. It looks only
at today's collection run and writes only the articles it has not seen
before, so each daily file is small and no article is ever fetched twice.
The weekly analysis rebuilds the full picture by reading the last seven of
these files.
"""

import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests
import trafilatura

from src.settings import (
    ARTICLE_SOURCES_DIR,
    SCRAPED_DIR,
    REQUEST_TIMEOUT,
    MIN_ARTICLE_WORDS,
    MAX_ARTICLE_WORDS,
    MIN_ARTICLE_CHARS,
    MAX_ARTICLE_CHARS,
    SCRAPE_WINDOW_DAYS,
)
from src.utils.io import find_dated_files, find_files_from_today, load_and_concat

# A common desktop browser user-agent used to reduce the chance of
# websites rejecting automated requests. 
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Seconds to wait between requests.
REQUEST_DELAY = 1.0

# Google News RSS links are redirect stubs, not publisher pages, so they
# cannot be scraped. Any URL on these hosts is skipped.
UNSCRAPEABLE_HOSTS = {"news.google.com"}

# Hosts that can be fetched but are not news coverage. Broad search terms
# such as "GPU" and "Cloud Computing" match package registries and academic
# journals, which are not public discussion of the AI industry and would
# skew the analysis.
NON_NEWS_HOSTS = {
    # Software package registries and code hosting
    "pypi.org",
    "npmjs.com",
    "github.com",
    # Academic journals and preprint servers
    "nature.com",
    "journals.plos.org",
    "sciencedirect.com",
    "springer.com",
    "arxiv.org",
    "biorxiv.org",
    "mdpi.com",
    "researchgate.net",
    # Aggregators and mailing lists that only carry stubs
    "biztoc.com",
    "lists.w3.org",
    "javascriptweekly.com",
}

# Statuses treated as settled: either we have the text, or we know we are
# never going to get it. An article with one of these is not looked at
# again. Anything else - a timeout, a blocked request, a run cut short -
# is worth another attempt tomorrow.
FINAL_STATUSES = {
    "ok",
    "too_short",
    "too_long",
    "unscrapeable",
    "non_news_source",
    "invalid_url",
    "title_only",
}

# The collector whose rows carry a headline and nothing more. Its links go
# to Google's redirect and consent pages rather than to articles, so no
# amount of retrying produces a body. Kept as a named constant because the
# scraper skips on it and the reason should be findable from the value.
TITLE_ONLY_SOURCE = "Google News RSS"

TEXT_COLUMNS = ["title", "author", "description", "content", "analysis_text", "full_text"]

def load_todays_raw_articles() -> pd.DataFrame:
    """
    Loads the raw article CSVs written by today's collection run.

    Both collectors write the same columns, so their files stack directly
    on top of each other. Identical articles are collapsed before a request is made.
    """
    csv_paths = find_files_from_today(ARTICLE_SOURCES_DIR, "*_articles_*.csv")

    if not csv_paths:
        raise FileNotFoundError(
            f"No collector CSVs from today found in {ARTICLE_SOURCES_DIR}. "
            "Run the collectors in src/data_collection first."
        )

    df = load_and_concat(csv_paths, label="articles")
    before = len(df)
    df = df.drop_duplicates(subset=["dedupe_key"], keep="last").reset_index(drop=True)

    print(f"  {len(df)} unique articles today ({before - len(df)} collected twice)")

    return df


def load_seen_keys() -> set[str]:
    """
    Collects the dedupe_keys of articles already scraped this window.

    Both collectors look back seven days, so most of what arrives today
    also arrived yesterday. Without this check the same article would be
    fetched once a day for a week - wasted requests, and needless load on
    the publisher.

    Only final statuses count as seen. A timeout or a blocked request is
    worth another attempt tomorrow, so those keys are left out and the
    article is retried.
    """
    paths = find_dated_files(
        SCRAPED_DIR, "scraped_articles_*.csv", max_age_days=SCRAPE_WINDOW_DAYS
    )

    if not paths:
        print("  No previous scrape in the window - starting fresh")
        return set()

    seen: set[str] = set()
    for path in paths:
        previous = pd.read_csv(path, usecols=lambda c: c in {"dedupe_key", "scrape_status"})

        if "scrape_status" not in previous.columns:
            print(f"  {path.name} has no scrape_status column - ignoring")
            continue

        final = previous[previous["scrape_status"].isin(FINAL_STATUSES)]
        seen.update(final["dedupe_key"].dropna().astype(str))

    print(f"  {len(seen)} articles already scraped in the last {SCRAPE_WINDOW_DAYS} days")

    return seen


def host_matches(netloc: str, hosts: set[str]) -> bool:
    """
    Check a URL's host against a set of domains, including subdomains.

    Publishers are inconsistent about the `www.` prefix and journals use
    subdomains, so `www.nature.com` and `nature.com` must both match the
    single entry "nature.com".
    """
    netloc = netloc.lower().split(":")[0]
    return any(netloc == host or netloc.endswith("." + host) for host in hosts)


def url_skip_reason(url: str | None) -> str | None:
    """
    Decide whether a URL is worth scraping.

    Returns None if the URL should be scraped, otherwise a status string
    explaining why it was skipped. Returning the reason rather than just
    True/False means the output data records *why* an article has no text.
    """
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return "invalid_url"

    netloc = urlparse(url).netloc

    if host_matches(netloc, UNSCRAPEABLE_HOSTS):
        return "unscrapeable"

    if host_matches(netloc, NON_NEWS_HOSTS):
        return "non_news_source"

    return None


def fetch_html(url: str) -> str | None:
    """
    Download the raw HTML of one article.

    Returns None if the request fails for any reason. A single unreachable
    site should never stop the whole run, so all request errors are caught.
    """
    try:
        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"    Request failed: {type(error).__name__}")
        return None

    return response.text


def extract_article_text(html: str, url: str) -> str | None:
    """
    Pull the main body text out of an article's HTML.

    trafilatura strips navigation, adverts, cookie banners and comments,
    leaving just the article body. `url` is passed so it can apply any
    site-specific extraction rules it knows about.
    """
    return trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=False,
        favor_precision=True,
    )


def classify_text(text: str | None) -> str:
    """
    Judge whether extracted text looks like a usable news article.

    This is the single place the length rules are applied, and it runs on
    the fetch path only. Articles scraped on an earlier day are skipped by
    `select_new_articles` - "too_short" and "too_long" are both in
    FINAL_STATUSES - so their labels stay as they were written that day.

    That means changing a threshold in settings.py does NOT re-label the
    existing corpus. It applies to newly fetched articles, and reaches the
    whole dataset only as the seven-day window rolls the old files out.

    Length is judged on words *and* characters, and the text has to satisfy
    both. Either measure alone has a blind spot the other covers - see the
    note above the thresholds in settings.py. Failing either one is enough
    to be labelled, so the two rules are combined with `or`, not `and`.
    """
    if not isinstance(text, str) or not text.strip():
        return "extraction_failed"

    # Text is kept either way so a flagged article can still be inspected,
    # but the label lets the analysis exclude it.
    word_count = len(text.split())
    char_count = len(text)

    # "Too long" is tested first, and the order matters. Text extracted
    # without spaces - a run-together blob - counts as a single word however
    # large it is, so a check on the minimum would label a 40,000-character
    # blob "too_short". Testing the maximum first gives it the label that
    # matches what it actually is.
    #
    # Nothing is misclassified by this order: no text can be over a maximum
    # and under a minimum on the same measure.
    if word_count > MAX_ARTICLE_WORDS or char_count > MAX_ARTICLE_CHARS:
        return "too_long"

    if word_count < MIN_ARTICLE_WORDS or char_count < MIN_ARTICLE_CHARS:
        return "too_short"

    return "ok"


def scrape_one(url: str) -> tuple[str | None, str]:
    """
    Scrape a single article.

    Returns a (full_text, status) pair. The status explains what happened
    so failures can be counted and investigated rather than silently lost.
    """
    html = fetch_html(url)
    if html is None:
        return None, "request_failed"

    text = extract_article_text(html, url)

    return text, classify_text(text)


def normalize_whitespace(value) -> str | float:
    """
    Collapse all whitespace in a text value down to single spaces.

    Article text arrives with newlines, carriage returns and non-breaking
    spaces embedded in it. Those are valid inside a quoted CSV field, but a
    stray carriage return makes Excel start a new row, which shears the
    table apart on screen. Flattening the text keeps one article on one
    line and loses nothing that matters for sentiment analysis.
    """
    if not isinstance(value, str):
        return value

    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def tidy_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply whitespace normalisation to every free-text column present.
    """
    df = df.copy()

    for column in TEXT_COLUMNS:
        if column in df.columns:
            df[column] = df[column].apply(normalize_whitespace)

    return df


def select_new_articles(df: pd.DataFrame, seen: set[str]) -> pd.DataFrame:
    """
    Drop the articles that a previous day in this window already settled.
    """
    is_new = ~df["dedupe_key"].astype(str).isin(seen)
    print(f"  {int(is_new.sum())} new, {int((~is_new).sum())} already scraped")

    return df[is_new].reset_index(drop=True)


def scrape_articles(df: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """
    Scrape the full text for every scrapeable article in `df`.

    Adds four columns: full_text, word_count, scrape_status and scraped_at.
    Every row here is expected to be new - articles seen on an earlier day
    are filtered out by `select_new_articles` before this runs. Set `limit`
    to try a small sample before committing to a full run.
    """
    df = df.copy()
    df["skip_reason"] = df["url"].apply(url_skip_reason)

    # Google News RSS is a title-only source, by construction rather than by
    # accident. Its links are consent and redirect interstitials rather than
    # article URLs, so there is no body text behind them to fetch - not text
    # that is hard to get, text that does not exist at the other end.
    #
    # These rows were already skipped by host match, but they were being
    # counted as "unscrapeable" alongside genuine failures, which made a
    # working pipeline look like it was losing most of its corpus. Marking
    # them separately keeps the failure counts honest.
    #
    # The rows themselves stay. Google News RSS earns its place through
    # headline coverage, and every one of them carries a title that the
    # cleaning, screening and title-level stages downstream still use.
    df.loc[df["source"] == TITLE_ONLY_SOURCE, "skip_reason"] = "title_only"

    full_texts: dict[int, str | None] = {}
    statuses: dict[int, str] = {}

    pending = list(df[df["skip_reason"].isna()].iterrows())

    if limit is not None:
        pending = pending[:limit]

    print(f"\n{len(pending)} to scrape")
    print("Skipped before fetching:")
    print(df["skip_reason"].value_counts().to_string(), "\n")

    try:
        for counter, (index, row) in enumerate(pending, start=1):
            print(f"[{counter}/{len(pending)}] {row['url'][:80]}")

            text, status = scrape_one(row["url"])
            full_texts[index] = text
            statuses[index] = status

            print(f"    {status}" + (f" ({len(text.split())} words)" if text else ""))

            # Be polite: pause before the next request.
            time.sleep(REQUEST_DELAY)
    except KeyboardInterrupt:
        # Stopping early should still save what we have, so the next run
        # picks these up from the cache instead of re-fetching them.
        print(f"\nInterrupted after {len(statuses)} articles - saving progress")

    # Assigning a Series aligns on the index, so rows that were never
    # visited come back as NaN. Fill those in with the reason why: either
    # the URL was skipped up front, or `limit` stopped us short of it.
    df["full_text"] = pd.Series(full_texts)
    df["scrape_status"] = pd.Series(statuses)
    df["scrape_status"] = (
        df["scrape_status"].fillna(df["skip_reason"]).fillna("not_attempted")
    )
    df["word_count"] = df["full_text"].fillna("").str.split().str.len()
    df["scraped_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return df.drop(columns=["skip_reason"])


def main() -> None:
    """
    Scrape today's newly collected articles and save them as one day's file.
    """
    print("Loading today's raw articles...")
    df = load_todays_raw_articles()

    print("\nChecking what has already been scraped...")
    seen = load_seen_keys()
    df = select_new_articles(df, seen)

    if df.empty:
        print("\nNothing new to scrape today - no file written.")
        return

    # Set `limit` to a small number to try a sample run; None scrapes
    # every new article.
    scraped = scrape_articles(df, limit=None)
    scraped = tidy_text_columns(scraped)

    print("\nResults by status:")
    print(scraped["scrape_status"].value_counts().to_string())

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = SCRAPED_DIR / f"scraped_articles_{timestamp}.csv"

    scraped.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(scraped)} new articles to {output_path}")


if __name__ == "__main__":
    main()
