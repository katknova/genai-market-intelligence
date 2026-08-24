"""
Turn raw scraped text into text that is safe to measure sentiment on.

This stage is deliberately conservative. The heavy lifting already happened
upstream: `trafilatura` (with favor_precision=True) stripped navigation and
adverts at extraction time, and `normalize_whitespace` in the scraper
flattened every article onto a single line. Profiling the corpus confirmed
it - zero HTML entities, zero stray newlines, zero literal "nan" strings.

So the job here is not to scrub. It is to remove a small, specific residue
that upstream tools cannot know is unwanted, and to do it without damaging
real article text.

Two columns are produced:

    clean_title   every row  - the headline, publisher suffix removed
    clean_body    'ok' rows  - the article body, boilerplate removed
    masked_title  every row  - clean_title, entity names neutralised
    masked_body   'ok' rows  - clean_body, entity names neutralised

The masked pair exists because the sentiment scorer and the company
detector want opposite things from the same sentence. See
`entity_matching.py` for why, and which names are affected.

No text is overwritten - `title` and the cleaned columns sit side by side,
so every edit can be inspected.

This stage does, however, narrow the dataset, and it is the only one that
does. Every stage before it follows "flag, don't destroy" so that decisions
stay reversible; this is the last stop before analysis, so it drops the rows
that cannot be scored and the columns nothing reads. Nothing is lost for
good - the deduplicated file upstream still holds every row and column.

Why this matters more than it looks: the next stage is VADER, which is a
*lexicon* scorer - it sums the sentiment weight of individual words. A
publisher's injected "Sign up to get all the top news" contains "top", a
positive word. It appears in dozens of articles from the same publisher, so
it does not average out as noise; it applies a systematic upward push to
that publisher's score. Removing it is about measurement accuracy, not tidiness.
"""

import re
from datetime import datetime, timezone

import pandas as pd

from src.preprocessing.entity_matching import mask_entities
from src.settings import PROCESSED_DIR, SCRAPED_DIR
from src.utils.io import find_dated_files
from src.utils.text import normalize_quotes, split_sentences, strip_publisher_suffix

# ---------------------------------------------------------------------
# Boilerplate sentences
# ---------------------------------------------------------------------
# Profiling showed most boilerplate sits in the MIDDLE of articles, not at
# the edges:
#
#     newsletter prompt    56% mid-article
#     read more / related  61% mid-article
#     advertisement       100% mid-article
#
# That rules out the simple approach of trimming the first or last
# paragraph. Instead each article is split into sentences and only the
# sentences matching one of these patterns are dropped. Everything else is
# left exactly as it was.
#
# Each pattern is written to match the *promotional shape* of the sentence,
# not merely a keyword. A bare r"newsletter" would gut a genuine article
# ABOUT the newsletter industry - requiring "sign up ... newsletter" means
# only the advert matches. This is the central risk of text cleaning: a
# rule that looks obviously right quietly destroys real content, and
# nothing raises an error. You simply end up with worse data.
BOILERPLATE_PATTERNS = [
    r"\bsign up (?:for|to)\b",              # "Sign up to the TechRadar Pro newsletter"
    r"\bsubscribe (?:now|today|to our|to the)\b",
    r"\bfollow (?:us|me) on\b",             # "Follow us on X"
    r"\ball rights reserved\b",             # copyright footers
    r"\boriginally (?:appeared|published) on\b",
    r"\bread more\s*:",                     # "Read more: ..." link stubs
    r"^\s*related\s*:",                     # "Related: ..." link stubs
    r"^\s*advertisement\s*\.?\s*$",         # a lone "Advertisement" marker
    r"\bclick here to\b",
    r"\bsee also\s*:",
]

# Combine into one pattern so each sentence is tested in a single pass.
# (?i) makes the whole thing case-insensitive.
BOILERPLATE = re.compile("(?i)" + "|".join(BOILERPLATE_PATTERNS))

# ---------------------------------------------------------------------
# HTML remnants
# ---------------------------------------------------------------------
# A general r"<[^>]+>" would be a mistake here. Profiling the tags found in
# the corpus showed only about half are HTML:
#
#     31 <br>      9 <string>          4 <string, Embedding<float>
#      9 </a>      3 <ACCOUNT_ID>      2 <ChatCompletion>
#      9 </div>    2 <ChatMessage>     2 <string, string>
#
# The right-hand column is C# generics inside genuine developer articles.
# A blanket tag-stripper would silently mangle them. So this pattern names
# the specific HTML tags we expect instead, and anything angle-bracketed
# that is not on this list survives untouched.
HTML_REMNANTS = re.compile(
    r"</?(?:br|a|p|div|span|em|strong|i|b|ul|ol|li|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)

# Bare URLs left in the body text. VADER cannot read a URL - it contributes
# no sentiment - but it does inflate word_count and can split sentences in
# odd places, so it is cleaner to remove it.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

# Sentence splitting now lives in utils/text.py, because the sentiment
# stage needs the same boundaries this one uses. See `split_sentences`.
#
# It is a rough splitter - it will break on "Dr. Smith" - but that is
# acceptable here. The worst case is that one real sentence gets split into
# two, and both halves are kept unless they match BOILERPLATE. It never
# causes text to be lost.

# Safety limit. If the boilerplate rules want to delete more than this
# share of an article, we assume the rules have misfired on an unusual
# article and keep the original instead. Better to leave one article
# slightly dirty than to silently reduce it to a fragment.
MAX_REMOVAL_RATIO = 0.40

# ---------------------------------------------------------------------
# What this stage leaves behind
# ---------------------------------------------------------------------
# Everything up to this point keeps every row and column, so any decision
# can be re-examined. This is the last stage before analysis, so it is the
# right place to stop carrying things nothing reads.
#
# Statuses whose rows are dropped entirely. `too_long` means the scraper
# judged the extraction too big to be a single article - in practice a
# live-blog or a link roundup where it grabbed the whole page. The text is
# not one article's text, so there is nothing meaningful to score.
#
# The threshold itself lives in settings.py, not here. This stage only acts
# on the label the scraper already applied.
DROP_STATUSES = {"too_long"}

# Columns nothing downstream reads.
#
#   description    Google News puts an <a href=...> tag here, not a summary
#   content        NewsAPI truncates it - 1,349 of 1,358 rows end "[+N chars]"
#   analysis_text  title + description, built by the collectors back when
#                  there was no scraper. clean_title and clean_body replaced
#                  it; nothing has read it since.
#   full_text      superseded by clean_body. The original is still in the
#                  deduplicated file if a cleaning rule ever needs checking.
#   deduplicated_at  one value for the whole file, already in the filename
DROP_COLUMNS = [
    "description",
    "content",
    "analysis_text",
    "full_text",
    "deduplicated_at",
]


def clean_title(title) -> str:
    """
    Tidy a headline: drop the publisher suffix, normalise punctuation.

    Runs on every row, including the Google News rows that have no body
    text - for those, the headline is the only text there is.
    """
    if not isinstance(title, str):
        return ""

    title = strip_publisher_suffix(title)
    title = normalize_quotes(title)

    return re.sub(r"\s+", " ", title).strip()


def drop_boilerplate_sentences(text: str) -> str:
    """
    Remove only the sentences that are publisher furniture.

    Splitting into sentences first is what makes this safe. A regex applied
    to the whole article would have to guess where the advert ends; working
    sentence by sentence means the boundary is decided by punctuation the
    publisher wrote, not by us.
    """
    sentences = split_sentences(text)
    kept = [s for s in sentences if not BOILERPLATE.search(s)]

    return " ".join(kept)


def clean_body(text) -> str:
    """
    Clean one article body, in the order the steps depend on each other.

    Order matters. URLs are removed before sentence splitting, because a
    URL ending in a full stop would otherwise create a false sentence
    boundary. Quotes are normalised before boilerplate matching, so a
    curly apostrophe cannot stop a pattern from matching.
    """
    # Rows with no scraped text (every Google News row, plus failed
    # fetches) return an empty string rather than the string "nan".
    if not isinstance(text, str) or not text.strip():
        return ""

    original = text

    text = HTML_REMNANTS.sub(" ", text)
    text = normalize_quotes(text)
    text = URL_PATTERN.sub(" ", text)
    text = drop_boilerplate_sentences(text)

    # Collapse any double spaces the removals left behind.
    text = re.sub(r"\s+", " ", text).strip()

    # The safety limit described above. `or 1` avoids dividing by zero on
    # an empty original.
    removed_ratio = 1 - (len(text) / (len(original) or 1))
    if removed_ratio > MAX_REMOVAL_RATIO:
        print(
            f"    [kept original] cleaning would have removed "
            f"{removed_ratio:.0%} of a {len(original)}-char article"
        )
        return re.sub(r"\s+", " ", original).strip()

    return text


def load_latest_deduplicated() -> pd.DataFrame:
    """
    Load the most recent deduplicated file.

    This stage runs after `deduplicate.py` in the weekly group, so it
    inherits that stage's `story_id` and `is_duplicate` columns rather than
    working them out again. Only the newest file is read: deduplicate
    already stacked the whole seven-day window into it, so reading more
    than one would double-count.
    """
    paths = find_dated_files(SCRAPED_DIR, "deduplicated_articles_*.csv")

    if not paths:
        raise FileNotFoundError(
            f"No deduplicated_articles_*.csv in {SCRAPED_DIR}. "
            "Run src/preprocessing/deduplicate.py first."
        )

    # find_dated_files returns oldest first, so the last one is the newest.
    latest = paths[-1]
    df = pd.read_csv(latest)
    print(f"  Loaded {len(df)} rows from {latest.name}")

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the cleaned columns to the dataset.
    """
    df = df.copy()

    print("\nCleaning titles...")
    df["clean_title"] = df["title"].apply(clean_title)

    print("Cleaning article bodies...")
    df["clean_body"] = df["full_text"].apply(clean_body)

    # A record of how much each article changed. Scanning this column for
    # unusually large numbers is the quickest way to catch a cleaning rule
    # that is doing more than intended.
    original_len = df["full_text"].fillna("").astype(str).str.len()
    df["body_chars_removed"] = (original_len - df["clean_body"].str.len()).clip(lower=0)

    df["clean_word_count"] = df["clean_body"].str.split().str.len()

    # Masked copies for the sentiment scorer, alongside - never replacing -
    # the clean columns.
    #
    # The two versions answer different questions and both are needed. The
    # scorer wants "Riot Platforms" gone, because VADER reads it as civil
    # unrest and scores the company -2.6. Company detection wants it
    # emphatically present, because the name is the thing it is looking
    # for. Masking in place would make the corpus unable to tell us which
    # companies it is about.
    print("Masking entity names for sentiment...")
    df["masked_title"] = df["clean_title"].apply(mask_entities)
    df["masked_body"] = df["clean_body"].apply(mask_entities)

    masked_rows = int(
        (df["masked_title"] != df["clean_title"]).sum()
        + (df["masked_body"] != df["clean_body"]).sum()
    )
    print(f"  Masked a name in {masked_rows:,} title/body fields")

    return df


def drop_unusable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows whose text cannot be analysed, before any cleaning happens.

    Doing this first rather than last means the cleaning rules never run on
    text we are about to throw away - and the safety-limit warnings that
    remain are all about articles we actually keep.
    """
    unusable = df["scrape_status"].isin(DROP_STATUSES)

    if unusable.any():
        counts = df.loc[unusable, "scrape_status"].value_counts()
        for status, n in counts.items():
            print(f"  Dropped {n} rows with status '{status}'")

    return df[~unusable].reset_index(drop=True)


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the columns nothing downstream reads.

    Done last, because clean_body is derived from full_text and
    body_chars_removed compares the two - the columns have to survive long
    enough to be used before they can be discarded.
    """
    present = [c for c in DROP_COLUMNS if c in df.columns]
    print(f"\n  Dropped {len(present)} unused columns: {', '.join(present)}")

    return df.drop(columns=present)


def report(df: pd.DataFrame) -> None:
    """
    Print what changed, so the run can be sanity-checked at a glance.
    """
    titles_changed = (df["title"].astype(str).str.strip() != df["clean_title"]).sum()
    print(f"\n  Titles changed : {titles_changed} of {len(df)}")

    bodies = df[df["clean_body"].str.len() > 0]
    touched = bodies[bodies["body_chars_removed"] > 0]

    print(f"  Bodies cleaned : {len(bodies)} ({len(touched)} had something removed)")

    if len(touched):
        print(f"  Characters removed - median: {int(touched['body_chars_removed'].median())}, "
              f"max: {int(touched['body_chars_removed'].max())}")

    if len(bodies):
        before = df.loc[bodies.index, "word_count"].sum()
        after = bodies["clean_word_count"].sum()
        print(f"  Total words: {before:,} -> {after:,} ({(before - after) / before:.1%} removed)")


def main() -> None:
    """
    Clean the deduplicated dataset and save it as a new file.
    """
    print("Loading the deduplicated dataset...")
    df = load_latest_deduplicated()

    print("\nRemoving rows that cannot be analysed...")
    df = drop_unusable_rows(df)

    result = clean(df)
    report(result)

    result = drop_unused_columns(result)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = PROCESSED_DIR / f"cleaned_articles_{timestamp}.csv"

    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(result)} rows x {len(result.columns)} columns to {output_path}")


if __name__ == "__main__":
    main()
