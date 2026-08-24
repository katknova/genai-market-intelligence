"""
Score the cleaned corpus with VADER and write one row per article.

This is the first stage that produces a finding rather than a better
version of the input, which is why its output lands in `data/sentiment/`
instead of alongside the prepared corpus in `data/processed/`.

Two scores are produced, and they are deliberately kept apart:

    title_*   every row      - the headline, scored as one unit
    body_*    'ok' rows only - the article, scored sentence by sentence

The body is scored per sentence and averaged rather than in one call.
Scoring a whole article saturates VADER's compound score - it is a sum,
so length alone drives it to an extreme - and the first run of this stage
measured that directly: 51% of bodies came out above 0.99 in absolute
value. `score_long_text` explains the arithmetic.

They are never averaged into one column. Body text exists for only about
half the corpus, and whether a scrape succeeded is not random - it depends
on the publisher's paywall and bot blocking. A blended column would
therefore change its own definition depending on the publisher, and the
bias would run along exactly the lines the analysis is trying to compare.

Which one is the headline metric is a reporting decision, not a technical
one. Titles cover the whole corpus with a consistent definition, so they
are the primary series; body scores are the deeper but narrower view.

The stage ends by printing a summary of checks - coverage, the label
split, the strongest scores at each end, and VADER's known weak spot on
financial verbs. Scheduled runs have no console, so that summary in the
log is the only evidence anyone will have that a week's scores are sane.
"""

from datetime import datetime, timezone

import pandas as pd

from src.settings import (
    BODY_SENTIMENT_CENTRE,
    BODY_SENTIMENT_DRIFT_TOLERANCE,
    BODY_SENTIMENT_STATUSES,
    PROCESSED_DIR,
    SENTIMENT_DIR,
    SENTIMENT_NEUTRAL_THRESHOLD,
)
from src.sentiment.sentiment_utils import (
    LONG_TEXT_COMPONENTS,
    SCORE_COMPONENTS,
    label_compound,
    score_long_text,
    score_text,
)
from src.utils.io import find_dated_files

# VADER's documented weak spot on news. Each of these carries a fixed
# lexicon weight that is often wrong in a market context: "plunge" is
# genuinely negative about a share price, but "kills the competition" is
# praise, and "cuts prices" is good news for buyers. The probe counts how
# much of the corpus rides on them so the limitation can be reported as a
# number rather than a hunch.
FINANCE_VERBS = [
    "plunge", "plunges", "plunged",
    "slash", "slashes", "slashed",
    "kill", "kills", "killed",
    "cut", "cuts",
    "beat", "beats",
    "crash", "crashes", "crashed",
    "soar", "soars", "soared",
    "tumble", "tumbles", "tumbled",
    "surge", "surges", "surged",
]


def load_latest_cleaned() -> tuple[pd.DataFrame, str]:
    """
    Read the most recent screened corpus.

    Only the newest file is used, not a window: `clean_text.py` has
    already stacked the last seven days into one frame, so reading more
    than one file would double-count.

    Reads the SCREENED file rather than the cleaned one, so the topic
    columns are available to report on. Note what this does NOT do: it
    does not filter off-topic rows out. Everything is still scored, and
    `report_topic_split` shows what the difference would be. Excluding
    them changes what the headline number means, so that is a decision to
    take on the evidence rather than a side effect of adding a screen.
    """
    paths = find_dated_files(PROCESSED_DIR, "screened_articles_*.csv")

    if not paths:
        raise SystemExit(
            f"No screened_articles_*.csv found in {PROCESSED_DIR}. "
            "Run the weekly group first: python run_pipeline.py --group weekly"
        )

    latest = paths[-1]
    df = pd.read_csv(latest)
    print(f"Loaded {len(df):,} rows from {latest.name}")

    return df, latest.name


def score_column(
    df: pd.DataFrame,
    text_column: str,
    prefix: str,
    mask: pd.Series,
    scorer=score_text,
    components: tuple[str, ...] = SCORE_COMPONENTS,
    centre: float = 0.0,
) -> pd.DataFrame:
    """
    Add `<prefix>_<component>` columns and `<prefix>_label` to the frame.

    `mask` decides which rows are scored at all. Rows outside it get NaN
    components and a None label, so "not eligible for scoring" stays
    distinguishable from "scored, and came out neutral".

    `scorer` is the thing that differs between the two columns: headlines
    go through `score_text` as a single unit, bodies through
    `score_long_text`, which scores sentence by sentence. Both return a
    dict keyed by `components`, so everything downstream is identical.
    """
    df = df.copy()

    texts = df[text_column].where(mask)
    scores = pd.DataFrame(
        [scorer(text) for text in texts],
        index=df.index,
    )

    for component in components:
        df[f"{prefix}_{component}"] = scores[component]

    df[f"{prefix}_label"] = df[f"{prefix}_compound"].map(
        lambda compound: label_compound(compound, centre=centre)
    )

    scored = df[f"{prefix}_compound"].notna().sum()
    print(f"  {prefix:<6} scored {scored:>6,} of {len(df):,} rows")

    return df


def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score headlines for every row and bodies for the rows we trust.
    """
    print("\nScoring...")

    # The masked columns, not the clean ones: entity names have been
    # replaced with a neutral placeholder so that a company called Riot is
    # not scored as civil unrest. See preprocessing/entity_matching.py.
    all_rows = pd.Series(True, index=df.index)
    df = score_column(df, "masked_title", "title", all_rows)

    # A populated clean_body is not enough - see BODY_SENTIMENT_STATUSES.
    body_ok = (
        df["scrape_status"].isin(BODY_SENTIMENT_STATUSES)
        & df["clean_body"].notna()
    )
    df = score_column(
        df,
        "masked_body",
        "body",
        body_ok,
        scorer=score_long_text,
        components=SCORE_COMPONENTS + LONG_TEXT_COMPONENTS,
        centre=BODY_SENTIMENT_CENTRE,
    )

    df["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return df


def report_coverage(df: pd.DataFrame) -> None:
    """
    Check 1: scored exactly the rows we intended, and no others.
    """
    print("\n" + "-" * 70)
    print("  Coverage")
    print("-" * 70)

    expected_body = int(
        (df["scrape_status"].isin(BODY_SENTIMENT_STATUSES) & df["clean_body"].notna()).sum()
    )
    actual_body = int(df["body_compound"].notna().sum())
    actual_title = int(df["title_compound"].notna().sum())

    print(f"  title scored : {actual_title:>6,} of {len(df):,}")
    print(f"  body  scored : {actual_body:>6,}  (expected {expected_body:,})")

    if actual_title != len(df):
        print(f"  WARNING: {len(df) - actual_title:,} rows have no title score")

    if actual_body != expected_body:
        print("  WARNING: body coverage does not match the eligible rows")

    # Zero must never stand in for missing - it is a real neutral score.
    for prefix in ("title", "body"):
        zeros = int((df[f"{prefix}_compound"] == 0).sum())
        print(f"  {prefix:<6} compound exactly 0.0 (genuine neutrals): {zeros:,}")


def report_distribution(df: pd.DataFrame) -> None:
    """
    Check 2: the label split, and whether it is implausibly neutral.
    """
    print("\n" + "-" * 70)
    print(f"  Label split  (neutral band +/-{SENTIMENT_NEUTRAL_THRESHOLD} around each centre)")
    print("-" * 70)

    centres = {"title": 0.0, "body": BODY_SENTIMENT_CENTRE}

    for prefix in ("title", "body"):
        counts = df[f"{prefix}_label"].value_counts()
        total = int(counts.sum())

        if total == 0:
            print(f"  {prefix}: nothing scored")
            continue

        centre = centres[prefix]
        print(f"  {prefix} ({total:,} scored, centre {centre:+.2f})")
        for label in ("positive", "neutral", "negative"):
            n = int(counts.get(label, 0))
            print(f"    {label:<9} {n:>6,}  {n / total:6.1%}")

        neutral_share = int(counts.get("neutral", 0)) / total
        if neutral_share > 0.80:
            print(f"    WARNING: {neutral_share:.0%} neutral - check the band or the text")

        # Saturation guard. A compound score pinned near +/-1 across most
        # of the corpus is the signature of scoring text that is too long
        # for VADER, which is why bodies are scored per sentence. If this
        # climbs again, the scorer is measuring length, not sentiment.
        compound = df[f"{prefix}_compound"].dropna()
        saturated = (compound.abs() > 0.99).mean()
        print(f"    |compound| > 0.99 : {saturated:6.1%}   median {compound.median():+.3f}")

        if saturated > 0.25:
            print("    WARNING: scores are saturating - is the text too long to score whole?")


def report_drift(df: pd.DataFrame) -> None:
    """
    Watch the body centre for drift, and say so when it moves.

    BODY_SENTIMENT_CENTRE is frozen on purpose: a threshold that follows
    each week's data would make the weeks incomparable, and comparability
    is the reason the analysis runs weekly at all. The cost of freezing it
    is that a genuine shift in the corpus - new search terms, a collector
    added, a change in which publishers dominate - would quietly push the
    labels off centre instead.

    So the constant does not move, and this reports when the data has.
    Deciding what to do about it is a judgement call, not something the
    stage should make on its own.
    """
    print("\n" + "-" * 70)
    print("  Body centre drift")
    print("-" * 70)

    body = df["body_compound"].dropna()

    if body.empty:
        print("  No body scores to check.")
        return

    observed = body.median()
    drift = observed - BODY_SENTIMENT_CENTRE

    print(f"  frozen centre  : {BODY_SENTIMENT_CENTRE:+.3f}")
    print(f"  this run       : {observed:+.3f}   (drift {drift:+.3f})")
    print(f"  tolerance      : +/-{BODY_SENTIMENT_DRIFT_TOLERANCE:.3f}")

    if abs(drift) > BODY_SENTIMENT_DRIFT_TOLERANCE:
        print(
            "\n  DRIFT: the corpus has moved away from the calibrated centre.\n"
            "  Check what changed - search terms, collectors, or which\n"
            "  publishers dominate the week - before trusting the labels.\n"
            "  Do NOT simply move the constant to match; see settings.py."
        )
    else:
        print("  within tolerance")


def report_topic_split(df: pd.DataFrame) -> None:
    """
    What the off-topic articles are doing to the body score.

    This is the evidence for whether the sentiment stage should exclude
    them. Hand-labelling found off-topic articles skew POSITIVE - 51% of
    them against 45% of the relevant ones - so they are not neutral filler
    diluting the signal, they are pushing it upward.

    That matters directly for BODY_SENTIMENT_CENTRE, which was calibrated
    on a corpus later measured at 43% contamination. If the two medians
    below differ much, the frozen centre is carrying the contamination
    inside it and needs re-deriving once the screen is trusted.
    """
    if "is_on_topic" not in df.columns:
        return

    print("\n" + "-" * 70)
    print("  On topic vs off topic")
    print("-" * 70)

    scored = df[df["body_compound"].notna()]

    if scored.empty:
        print("  No body scores to compare.")
        return

    for label, subset in (
        ("on topic", scored[scored["is_on_topic"] == True]),  # noqa: E712
        ("off topic", scored[scored["is_on_topic"] == False]),  # noqa: E712
        ("not measured", scored[scored["is_on_topic"].isna()]),
    ):
        if subset.empty:
            print(f"  {label:<13} none")
            continue

        counts = subset["body_label"].value_counts(normalize=True)
        print(f"  {label:<13} {len(subset):>5,} scored"
              f"   median {subset['body_compound'].median():+.3f}"
              f"   pos {counts.get('positive', 0):>5.1%}"
              f"   neu {counts.get('neutral', 0):>5.1%}"
              f"   neg {counts.get('negative', 0):>5.1%}")

    on = scored[scored["is_on_topic"] == True]["body_compound"]  # noqa: E712
    off = scored[scored["is_on_topic"] == False]["body_compound"]  # noqa: E712

    if not on.empty and not off.empty:
        gap = off.median() - on.median()
        print(f"\n  off-topic articles score {gap:+.3f} against on-topic ones")

        if abs(gap) > 0.02:
            print("  The screen would move the corpus median. BODY_SENTIMENT_CENTRE")
            print("  was calibrated before the screen existed - re-derive it before")
            print("  comparing screened weeks to unscreened ones.")


def report_extremes(df: pd.DataFrame, n: int = 8) -> None:
    """
    Check 3: face validity. Read these and judge whether VADER is right.

    Both columns are shown, body first: it is the metric the research
    leads on, so it is the one whose errors matter most. Articles are
    named by their headline either way, because that is what a human can
    actually judge at a glance - but the score beside a body row is the
    body's, not the headline's.
    """
    print("\n" + "-" * 70)
    print(f"  Face validity - strongest {n} articles at each end")
    print("-" * 70)

    for prefix, label in (("body", "BODY"), ("title", "TITLE")):
        column = f"{prefix}_compound"
        scored = df[df[column].notna()]

        if scored.empty:
            continue

        for direction, frame in (
            ("most positive", scored.nlargest(n, column)),
            ("most negative", scored.nsmallest(n, column)),
        ):
            print(f"\n  {label} - {direction}")
            for _, row in frame.iterrows():
                title = str(row["clean_title"])[:80]
                print(f"    {row[column]:+.3f}  {title}")


def report_finance_verbs(df: pd.DataFrame) -> None:
    """
    Check 4: how much of the corpus rides on VADER's known weak spot.
    """
    print("\n" + "-" * 70)
    print("  Financial-verb probe")
    print("-" * 70)

    pattern = r"\b(?:" + "|".join(FINANCE_VERBS) + r")\b"
    hits = df["clean_title"].fillna("").str.contains(pattern, case=False, regex=True)
    scored = df["title_compound"].notna()

    affected = df[hits & scored]
    non_neutral = affected[affected["title_label"] != "neutral"]

    print(f"  headlines containing a probe verb : {int(hits.sum()):,} of {len(df):,}")
    print(f"  of those, scored non-neutral      : {len(non_neutral):,}")

    if len(df):
        print(f"  share of corpus at risk           : {len(non_neutral) / len(df):.1%}")

    print("\n  Sample - judge these by eye:")
    for _, row in non_neutral.head(8).iterrows():
        title = str(row["clean_title"])[:88]
        print(f"    {row['title_compound']:+.3f}  {title}")


def report_agreement(df: pd.DataFrame) -> None:
    """
    Check 5: how often the headline and the body tell different stories.
    """
    print("\n" + "-" * 70)
    print("  Title vs body")
    print("-" * 70)

    both = df[df["title_compound"].notna() & df["body_compound"].notna()]

    if both.empty:
        print("  No rows scored on both.")
        return

    agree = (both["title_label"] == both["body_label"]).sum()
    correlation = both["title_compound"].corr(both["body_compound"])

    print(f"  rows scored on both : {len(both):,}")
    print(f"  labels agree        : {agree:,}  ({agree / len(both):.1%})")
    print(f"  compound correlation: {correlation:+.3f}")

    # The mean hides shape, so report how mixed the average article is.
    print(
        f"  sentences per body  : median {both['body_sentences'].median():.0f}"
        f"  (positive {both['body_pos_share'].mean():.1%},"
        f" negative {both['body_neg_share'].mean():.1%} of sentences)"
    )


def main() -> None:
    df, source_name = load_latest_cleaned()
    df = add_sentiment(df)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = SENTIMENT_DIR / f"sentiment_articles_{timestamp}.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    report_coverage(df)
    report_distribution(df)
    report_drift(df)
    report_topic_split(df)
    report_extremes(df)
    report_finance_verbs(df)
    report_agreement(df)

    print("\n" + "=" * 70)
    print(f"  Scored {len(df):,} rows from {source_name}")
    print(f"  Saved to {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
