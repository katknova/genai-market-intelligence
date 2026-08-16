"""
Identify duplicate stories and failed extractions in the scraped dataset.

The same story reaches us more than once: syndicated by several outlets,
published at two URLs by one outlet, or picked up by both collectors. Left
alone, a single story would be counted several times and would quietly
carry extra weight in every sentiment average.

Nothing is deleted here. Rows are flagged instead, so the decisions stay
visible and auditable in the saved file.

This is the first stage of the weekly analysis. It reads the last seven
daily scrape files and treats them as one corpus, which is what makes the
output a rolling weekly picture rather than an ever-growing archive.
"""

import re
from datetime import datetime, timezone

import pandas as pd

from src.scraping.article_scraper import classify_text
from src.settings import SCRAPED_DIR, SCRAPE_WINDOW_DAYS
from src.utils.io import find_dated_files, load_and_concat
from src.utils.text import strip_publisher_suffix

# Preference order when choosing which row of a duplicate group to keep.
# Lower is better, so a fully scraped article always beats a bare headline.
STATUS_PRIORITY = {
    "ok": 0,
    "too_long": 1,
    "too_short": 2,
    "boilerplate": 3,
    "unscrapeable": 4,
    "non_news_source": 5,
    "request_failed": 6,
    "extraction_failed": 7,
    "not_attempted": 8,
    "invalid_url": 9,
}

# Statuses that were a verdict about the text's LENGTH, and so can be
# re-judged from the text itself on every run.
#
# Deliberately excludes the others. "unscrapeable", "non_news_source",
# "request_failed" and "invalid_url" describe what happened when we tried to
# fetch the page, not what the text looks like - those rows have no text to
# re-judge, and re-running the length rule on them would relabel every one
# of them "extraction_failed".
LENGTH_STATUSES = {"ok", "too_short", "too_long"}

# The publisher-suffix rule now lives in src/utils/text.py, because
# clean_text.py needs exactly the same one. If the two ever disagreed, a
# story could be deduplicated under one form of its title and analysed
# under another.


def load_window_scraped() -> pd.DataFrame:
    """
    Load every daily scrape file inside the analysis window.

    Each daily run writes only the articles it saw for the first time, so
    stacking the files rebuilds the week without repeating anything. The
    dedupe_key pass is a safety net for the edges - an article scraped just
    before midnight can land in two files.
    """
    paths = find_dated_files(
        SCRAPED_DIR, "scraped_articles_*.csv", max_age_days=SCRAPE_WINDOW_DAYS
    )

    if not paths:
        raise FileNotFoundError(
            f"No scraped_articles_*.csv from the last {SCRAPE_WINDOW_DAYS} days "
            f"in {SCRAPED_DIR}. Run src/scraping/article_scraper.py first."
        )

    df = load_and_concat(paths, label="articles")
    df = df.drop_duplicates(subset=["dedupe_key"], keep="last").reset_index(drop=True)

    print(f"  {len(df)} articles across {len(paths)} daily files")

    return df


def normalize_title(title) -> str:
    """
    Reduce a headline to a comparable key.

    Strips the publisher suffix, lowercases, and turns punctuation into
    spaces so that "AI data-centre race" and "AI data centre race" match.
    """
    if not isinstance(title, str):
        return ""

    title = strip_publisher_suffix(title)
    title = title.lower()
    title = re.sub(r"[^a-z0-9]+", " ", title)

    return title.strip()


def relabel_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-apply the scraper's length rule to every article in the window.

    The scraper labels an article once, on the day it is fetched, and then
    never looks at it again - the incremental logic skips anything already
    settled. That makes the labels a record of what the thresholds were on
    the day of the scrape, so changing a threshold would otherwise take a
    full seven days to reach the whole corpus, and old and new rules would
    be mixed together in the meantime.

    Re-judging here keeps the thresholds live: edit settings.py, run the
    weekly group, and the entire window is labelled consistently. The rule
    itself is not duplicated - this calls the scraper's own classify_text.

    Only length verdicts are revisited; see LENGTH_STATUSES above. This runs
    before flag_boilerplate so it cannot overwrite that stage's labels.
    """
    df = df.copy()

    eligible = df["scrape_status"].isin(LENGTH_STATUSES)
    before = df.loc[eligible, "scrape_status"]
    after = df.loc[eligible, "full_text"].apply(classify_text)

    changed = before != after
    if changed.any():
        print(f"  Re-labelled {int(changed.sum())} rows under the current thresholds:")
        for (was, now), n in before[changed].groupby([before[changed], after[changed]]).size().items():
            print(f"    {was} -> {now}: {n}")
    else:
        print("  No rows changed length label")

    df.loc[eligible, "scrape_status"] = after

    return df


def flag_boilerplate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Find rows whose "article text" is really site furniture.

    If several different headlines share character-identical body text,
    that text cannot be any of their articles - the extractor has grabbed
    a navigation menu or headline sidebar instead. Genuine duplicates of
    one story share both the text *and* the headline, so requiring more
    than one distinct title separates the two cases.
    """
    df = df.copy()

    has_text = df["full_text"].notna() & (df["full_text"].astype(str).str.strip() != "")
    candidates = df[has_text]

    grouped = candidates.groupby("full_text")["title"].nunique()
    suspect_texts = set(grouped[grouped > 1].index)

    is_boilerplate = has_text & df["full_text"].isin(suspect_texts)

    print(f"  Flagged {int(is_boilerplate.sum())} rows as boilerplate extractions")

    df.loc[is_boilerplate, "scrape_status"] = "boilerplate"

    return df


def assign_story_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group rows that tell the same story.

    Matching is on the normalised headline. Rows without a usable title
    get their own unique id so they are never merged with anything else.
    """
    df = df.copy()
    df["norm_title"] = df["title"].apply(normalize_title)

    # A blank key would collapse every untitled row into one story, so
    # fall back to the row's own dedupe_key to keep it separate.
    blank = df["norm_title"] == ""
    df.loc[blank, "norm_title"] = "untitled:" + df.loc[blank, "dedupe_key"].astype(str)

    df["story_id"] = df["norm_title"]

    return df.drop(columns=["norm_title"])


def flag_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each story, keep the best row and flag the rest.

    "Best" means the most complete version: a successfully scraped article
    beats a headline-only row, longer text beats shorter, and an earlier
    publication date breaks any remaining tie so the original report is
    preferred over later pickups.
    """
    df = df.copy()

    df["status_rank"] = df["scrape_status"].map(STATUS_PRIORITY).fillna(99)
    df["published_sort"] = pd.to_datetime(
        df["published_at"], errors="coerce", utc=True, format="mixed"
    )

    ordered = df.sort_values(
        by=["story_id", "status_rank", "word_count", "published_sort"],
        ascending=[True, True, False, True],
        na_position="last",
    )

    # The first row of each story group is the one we keep.
    df["is_duplicate"] = ordered.duplicated("story_id", keep="first").reindex(df.index)
    df["story_row_count"] = df.groupby("story_id")["story_id"].transform("size")

    return df.drop(columns=["status_rank", "published_sort"])


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full deduplication pass over the scraped dataset.
    """
    df = relabel_lengths(df)
    df = flag_boilerplate(df)
    df = assign_story_ids(df)
    df = flag_duplicates(df)
    df["deduplicated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return df


def main() -> None:
    """
    Flag duplicates and boilerplate, then save the annotated dataset.
    """
    print(f"Loading the last {SCRAPE_WINDOW_DAYS} days of scraped articles...")
    df = load_window_scraped()

    print("\nRe-checking article lengths and failed extractions...")
    result = deduplicate(df)

    duplicates = int(result["is_duplicate"].sum())
    print(f"\n  Flagged {duplicates} rows as duplicates of an earlier story")
    print(f"  Distinct stories: {result['story_id'].nunique()}")

    usable = result[(~result["is_duplicate"]) & (result["scrape_status"] == "ok")]
    print(f"\nUsable articles for analysis: {len(usable)}")

    print("\nStatus after deduplication:")
    print(result["scrape_status"].value_counts().to_string())

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = SCRAPED_DIR / f"deduplicated_articles_{timestamp}.csv"

    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(result)} rows to {output_path}")


if __name__ == "__main__":
    main()
