"""
Measure how much each article is actually about this project's subject.

The corpus is contaminated. Hand-labelling 150 articles on 2026-08-19 found
43% of it off topic: typhoons, Indian domestic politics, gaming laptop
deals, a warez site's software release listings. The cause was two-fold -
the collectors sent unquoted multi-word queries, so NewsAPI matched
`Data Centre` on the word "centre" alone, and "GPU" is a word that belongs
to consumer gaming as much as to AI infrastructure.

Both causes are now fixed at source: queries are quoted, and "GPU" has been
replaced by "AI Chip". This stage is the second line - it catches what still
gets through, and it measures the problem so the next run can be compared to
this one rather than to a hunch.

The measure is topic-word density: mentions of TOPIC_VOCABULARY per 1,000
words. Against the hand labels the separation is wide - relevant articles run
a median of 14 per 1,000 words, off-topic ones 1 - which is what makes a
single threshold viable.

It FLAGS, it does not delete. Every stage before clean_text.py works that
way so decisions stay reversible, and this one has more reason than most:
the vocabulary and the threshold are both provisional, and a stage that had
thrown rows away would leave nothing to re-measure them against.
"""

import re
from datetime import datetime, timezone

import pandas as pd

from src.entities import TOPIC_VOCABULARY
from src.settings import PROCESSED_DIR, TOPIC_DENSITY_THRESHOLD
from src.utils.io import find_dated_files

# One pattern, alternating the vocabulary, anchored on word boundaries.
#
# The boundaries are the whole point. A bare "ai" would fire inside "said",
# "Dubai" and "chair", and that is exactly the failure that put 86% of the
# `Data Centre` query off topic - "centre" matching inside text about
# typhoons and central government. The vocabulary entries are already
# regex fragments (see entities.py), so they are not escaped here.
TOPIC_PATTERN = re.compile(
    r"\b(?:" + "|".join(TOPIC_VOCABULARY) + r")\b",
    re.IGNORECASE,
)

# Below this many words, a density is arithmetic rather than evidence: a
# 40-word stub with two hits scores 50 per 1,000 and tells us nothing. Such
# rows are left undecided instead of being given a confident answer.
MIN_WORDS_FOR_DENSITY = 100


def count_topic_mentions(text) -> int:
    """
    Count topic-vocabulary hits in one piece of text.
    """
    if not isinstance(text, str) or not text.strip():
        return 0

    return len(TOPIC_PATTERN.findall(text))


def add_topic_relevance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add `topic_mentions`, `topic_density` and `is_on_topic`.

    The count runs on the CLEAN columns, not the masked ones. Masking
    replaces tracked company names with a neutral placeholder so VADER does
    not read "Riot" as civil unrest - useful for scoring, wrong here, since
    a name like Nvidia is one of the strongest signals that an article is
    on topic.

    All three columns are stored, not just the boolean. A threshold
    decision you cannot re-derive is one you cannot revisit, and both the
    threshold and the vocabulary behind it are expected to move.
    """
    df = df.copy()

    print("\nMeasuring topic relevance...")

    title_hits = df["clean_title"].apply(count_topic_mentions)
    body_hits = df["clean_body"].apply(count_topic_mentions)
    df["topic_mentions"] = title_hits + body_hits

    # Recomputed rather than taken from clean_word_count, so this stage
    # cannot silently disagree with itself if that column is ever derived
    # differently upstream.
    words = df["clean_body"].fillna("").astype(str).str.split().str.len()

    # Rows with no usable body get NaN, not zero, and not a title-only
    # density. Every Google News RSS row is in this group - all 1,814 of
    # them are unscrapeable - so this is a large and specific population,
    # and giving it a fabricated score would hide that. `is_on_topic`
    # stays null for them: "not measured" is a different fact from
    # "measured and off topic", and the analysis needs to tell them apart.
    measurable = words >= MIN_WORDS_FOR_DENSITY

    df["topic_density"] = (df["topic_mentions"] / words.where(measurable) * 1000).round(2)
    df["is_on_topic"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[measurable, "is_on_topic"] = (
        df.loc[measurable, "topic_density"] >= TOPIC_DENSITY_THRESHOLD
    )

    return df


def report(df: pd.DataFrame) -> None:
    """
    Print what the screen did, so a bad vocabulary shows up as a number.

    Scheduled runs have no console, so this summary in the log is the only
    evidence anyone will have that the screen behaved.
    """
    print("\n" + "-" * 70)
    print(f"  Topic relevance  (threshold {TOPIC_DENSITY_THRESHOLD} mentions per 1,000 words)")
    print("-" * 70)

    total = len(df)
    measured = df["is_on_topic"].notna()
    on_topic = (df["is_on_topic"] == True).sum()  # noqa: E712 - pd.NA safety
    off_topic = (df["is_on_topic"] == False).sum()  # noqa: E712

    print(f"  rows              : {total:,}")
    print(f"  not measurable    : {total - int(measured.sum()):,}  "
          f"(no body, or under {MIN_WORDS_FOR_DENSITY} words)")
    print(f"  on topic          : {int(on_topic):,}")
    print(f"  off topic         : {int(off_topic):,}")

    if measured.sum():
        print(f"  share on topic    : {on_topic / measured.sum():.1%} of those measured")

        density = df.loc[measured, "topic_density"]
        print(f"  density - median {density.median():.1f}, "
              f"25th {density.quantile(0.25):.1f}, 75th {density.quantile(0.75):.1f}")

        # A screen that keeps everything is not screening, and one that
        # keeps almost nothing has a broken vocabulary. Both are far more
        # likely than a subtly wrong threshold, and both are silent.
        share = on_topic / measured.sum()
        if share > 0.95:
            print("  WARNING: almost nothing screened out - is the vocabulary too broad?")
        elif share < 0.25:
            print("  WARNING: most rows screened out - check the vocabulary before trusting this")

    if "query" in df.columns and measured.sum():
        print("\n  By query (measured rows only)")
        grouped = df[measured].groupby("query")["is_on_topic"]
        summary = grouped.agg(["size", "sum"])
        summary["on_topic_share"] = summary["sum"] / summary["size"]
        summary = summary.sort_values("on_topic_share")

        for query, row in summary.iterrows():
            print(f"    {str(query):<24} {int(row['sum']):>4} of {int(row['size']):>4}"
                  f"   {row['on_topic_share']:>6.1%} on topic")

    if "source" in df.columns:
        print("\n  By collector")
        for source, group in df.groupby("source"):
            group_measured = group["is_on_topic"].notna()
            if group_measured.sum():
                share = (group["is_on_topic"] == True).sum() / group_measured.sum()  # noqa: E712
                print(f"    {str(source):<20} {int(group_measured.sum()):>5,} measurable"
                      f"   {share:>6.1%} on topic")
            else:
                print(f"    {str(source):<20} {0:>5,} measurable   "
                      f"(all {len(group):,} rows unmeasurable)")

    print("\n  Weakest 8 articles that still passed - judge these by eye:")
    passed = df[df["is_on_topic"] == True]  # noqa: E712
    for _, row in passed.nsmallest(8, "topic_density").iterrows():
        print(f"    {row['topic_density']:>6.1f}  {str(row['clean_title'])[:74]}")

    print("\n  Strongest 8 articles that were screened out - these are the misses:")
    dropped = df[df["is_on_topic"] == False]  # noqa: E712
    for _, row in dropped.nlargest(8, "topic_density").iterrows():
        print(f"    {row['topic_density']:>6.1f}  {str(row['clean_title'])[:74]}")


def load_latest_cleaned() -> tuple[pd.DataFrame, str]:
    """
    Read the newest cleaned corpus.
    """
    paths = find_dated_files(PROCESSED_DIR, "cleaned_articles_*.csv")

    if not paths:
        raise SystemExit(
            f"No cleaned_articles_*.csv found in {PROCESSED_DIR}. "
            "Run the weekly group first: python run_pipeline.py --group weekly"
        )

    latest = paths[-1]
    df = pd.read_csv(latest)
    print(f"Loaded {len(df):,} rows from {latest.name}")

    return df, latest.name


def main() -> None:
    df, source_name = load_latest_cleaned()
    df = add_topic_relevance(df)
    report(df)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = PROCESSED_DIR / f"screened_articles_{timestamp}.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print(f"  Screened {len(df):,} rows from {source_name}")
    print(f"  Saved to {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
