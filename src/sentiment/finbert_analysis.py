"""
Score the cleaned corpus with FinBERT, as a rival to the VADER stage.

Both stages are kept deliberately. They fail in different ways, so where
they agree we have two independent methods saying the same thing, and where
they disagree we have a list of articles worth a human's attention. Running
only the winner would throw that away.

What FinBERT does differently
-----------------------------
VADER is a lexicon: it sums per-word weights and knows nothing of context.
That produced two measured failures on this corpus - a company called Riot
scored as civil unrest, and "strikes a deal" scored as industrial action,
which we could not correct without also breaking the 85 genuine military
"strikes" in the same week's articles.

FinBERT is BERT fine-tuned on labelled financial news. It reads words in
context, so the two senses of "strikes" are different inputs to it. More
importantly for us, its neutral class is *learned from labelled examples*
rather than drawn as a band around a chosen point. If it works, the
BODY_SENTIMENT_CENTRE calibration - the +0.15 offset we cannot yet
distinguish from genuine promotional tone - stops being needed at all.

Chunking
--------
BERT reads at most 512 word-pieces, roughly 380 words, and most bodies here
are longer. So a body is scored in chunks and the results are combined,
which is the same shape of solution as VADER's per-sentence scoring but at
a much larger window - the model sees a few paragraphs of context at once
rather than one sentence.

Chunks are combined by taking direction from the chunks that express
something and counting the neutral ones separately - see
`aggregate_document`, which explains why averaging over all chunks was
tried first and had to be abandoned. The resulting `finbert_score` sits on
-1..+1, directly comparable to VADER's compound.
"""

import sys
from datetime import datetime, timezone

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.settings import BODY_SENTIMENT_STATUSES, PROCESSED_DIR, SENTIMENT_DIR
from src.utils.io import find_dated_files

MODEL_NAME = "ProsusAI/finbert"

# 512 is the model's hard limit including its two special tokens, so the
# text itself gets 510. Chunks are built from whole words to avoid cutting
# a sentence mid-clause, which is where a classifier is most likely to be
# misled.
MAX_TOKENS = 510
WORDS_PER_CHUNK = 300

# Batch size for inference. Larger is faster but holds more in memory;
# 16 keeps a CPU run comfortable on an ordinary laptop.
BATCH_SIZE = 16

_tokenizer = None
_model = None


def printable(text) -> str:
    """
    Make a headline safe to print whatever the console encoding is.

    Headlines in this corpus carry rupee signs, curly quotes and CJK
    characters. When output goes to a terminal that is fine, but a
    scheduled run redirects to a file, where Python falls back to the
    system codepage - and a single unencodable character raises
    UnicodeEncodeError. A whole run's summary was lost to one rupee sign
    this way, after the scoring had already finished.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"

    return str(text).encode(encoding, errors="replace").decode(encoding)


def load_model():
    """
    Load FinBERT once, on first use.

    Deferred rather than loaded at import so that merely importing this
    module - to read a constant, say - does not pull 440MB into memory.

    The weights come from the local HuggingFace cache. The first ever run
    downloads them, which means the first run must NOT be the scheduled
    one: a task that wakes without a network is exactly how the pipeline
    lost 2026-08-16.
    """
    global _tokenizer, _model

    if _model is None:
        print(f"Loading {MODEL_NAME} ...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()  # inference mode: no dropout, deterministic output
        print(f"  labels: {_model.config.id2label}")

    return _tokenizer, _model


def chunk_text(text: str, words_per_chunk: int = WORDS_PER_CHUNK) -> list[str]:
    """
    Split text into word-count chunks that fit inside the model's window.

    Word count is a proxy for token count and deliberately conservative -
    300 words is comfortably under 510 word-pieces even for text full of
    long or unusual words, which technical articles are.
    """
    words = text.split()

    return [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), words_per_chunk)
    ]


def score_chunks(chunks: list[str], progress_every: int = 0) -> list[dict[str, float]]:
    """
    Run the model over chunks, returning a probability dict for each.

    Chunks from every article are passed in together rather than one
    article at a time, and they are processed SHORTEST FIRST.

    The sorting is what makes the batching pay. Every sequence in a batch
    is padded to the length of the longest one in it, and the model then
    computes over the padding as if it were text. Batching a 40-word tail
    chunk together with a 300-word one means the short chunk costs as much
    as the long one. Grouping similar lengths together is what removes
    that waste - without it, simply filling the batches made the run
    *slower* (53.4 min against 45.2), because full batches of mixed
    lengths pad more, not less.

    Results are returned in the caller's original order, so the sorting
    is invisible from outside.
    """
    tokenizer, model = load_model()

    # Sort by word count as a cheap proxy for token count; tokenising
    # everything up front just to sort it would cost more than it saves.
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].split()))
    results: list[dict[str, float] | None] = [None] * len(chunks)

    for start in range(0, len(order), BATCH_SIZE):
        positions = order[start : start + BATCH_SIZE]
        batch = [chunks[i] for i in positions]

        if progress_every and start % progress_every == 0 and start:
            print(f"  {start:,}/{len(chunks):,} chunks", flush=True)

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )

        # no_grad: we are not training, and gradients would triple the
        # memory used for no benefit.
        with torch.no_grad():
            logits = model(**encoded).logits

        probabilities = torch.softmax(logits, dim=1)

        for position, row in zip(positions, probabilities):
            results[position] = {
                model.config.id2label[i].lower(): float(row[i])
                for i in range(len(row))
            }

    return results


EMPTY_DOCUMENT = {
    "score": float("nan"),
    "positive": float("nan"),
    "neutral": float("nan"),
    "negative": float("nan"),
    "chunks": float("nan"),
    "opinionated": float("nan"),
    "pos_chunks": float("nan"),
    "neg_chunks": float("nan"),
    "label": None,
}


def aggregate_document(scored: list[dict[str, float]]) -> dict:
    """
    Combine one article's chunk results into a single row of numbers.

    The first version of this averaged the three class probabilities over
    every chunk and took the argmax, and it was wrong in a way worth
    recording. Most chunks of any news article are factual filler that
    the model correctly calls neutral, so averaging let the filler outvote
    the opinionated passages - and the longer the article, the heavier
    that vote. Measured: articles of 7+ chunks came out 93.6% neutral
    against 62.7% for articles of 1-2, and mean absolute score fell from
    0.316 to 0.124. That is a property of the averaging, not of the news.

    It is the same failure as VADER saturating on long text, in the
    opposite direction, and it has the same shape of fix: aggregate in a
    way that does not scale with length.

    So direction is taken only from the chunks that actually express
    something, and the neutral chunks are counted separately as a measure
    of how opinionated the article is overall:

        score        mean signed score across NON-NEUTRAL chunks only
        opinionated  share of chunks the model did not call neutral
        label        which way the non-neutral chunks lean, by vote

    An article whose every chunk is neutral scores 0.0 and is labelled
    neutral - genuinely neutral, rather than diluted into neutrality.
    """
    if not scored:
        return dict(EMPTY_DOCUMENT)

    labels = [
        max(("positive", s["positive"]), ("neutral", s["neutral"]), ("negative", s["negative"]),
            key=lambda pair: pair[1])[0]
        for s in scored
    ]

    positive_chunks = labels.count("positive")
    negative_chunks = labels.count("negative")
    opinionated = [
        s for s, label in zip(scored, labels) if label != "neutral"
    ]

    if opinionated:
        score = sum(s["positive"] - s["negative"] for s in opinionated) / len(opinionated)
    else:
        score = 0.0

    if positive_chunks > negative_chunks:
        label = "positive"
    elif negative_chunks > positive_chunks:
        label = "negative"
    else:
        label = "neutral"

    return {
        "score": score,
        # The plain probability means are kept alongside, because they are
        # what the first run reported and what most FinBERT write-ups use.
        "positive": sum(s["positive"] for s in scored) / len(scored),
        "neutral": sum(s["neutral"] for s in scored) / len(scored),
        "negative": sum(s["negative"] for s in scored) / len(scored),
        "chunks": float(len(scored)),
        "opinionated": len(opinionated) / len(scored),
        "pos_chunks": positive_chunks / len(scored),
        "neg_chunks": negative_chunks / len(scored),
        "label": label,
    }


def load_latest_screened() -> tuple[pd.DataFrame, str]:
    """
    Read the most recent screened corpus.

    Screened, not cleaned. This used to read cleaned_articles_*.csv, which
    was correct while FinBERT was an experiment run by hand alongside
    VADER. As the pipeline's sentiment stage it has to run after the
    relevance screen and carry its columns forward: without `is_on_topic`
    the sentiment output cannot be reported on-topic-only, and roughly a
    quarter of screen-passed articles turn out to be off topic even after
    the screen has had its say.
    """
    paths = find_dated_files(PROCESSED_DIR, "screened_articles_*.csv")

    if not paths:
        raise SystemExit(
            f"No screened_articles_*.csv found in {PROCESSED_DIR}. "
            "The relevance stage has to run before sentiment."
        )

    latest = paths[-1]
    df = pd.read_csv(latest)
    print(f"Loaded {len(df):,} rows from {latest.name}")

    return df, latest.name


def add_finbert_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score the bodies we trust, leaving everything else NaN.

    Returns the annotated frame and a second frame of per-chunk results.
    The chunk-level detail is saved because the first run could not be
    re-aggregated without repeating 45 minutes of inference - only the
    averages had been kept. Storing the chunks means any future change to
    how they are combined can be tested against the existing scores.
    """
    df = df.copy()

    eligible = (
        df["scrape_status"].isin(BODY_SENTIMENT_STATUSES)
        & df["masked_body"].notna()
    )
    print(f"\nPreparing {int(eligible.sum()):,} bodies...")

    # Flatten every article's chunks into one list, remembering which row
    # each came from, so the model sees full batches regardless of how
    # many chunks any single article happens to have.
    all_chunks: list[str] = []
    owners: list = []

    for index in df.index[eligible]:
        for chunk in chunk_text(df.at[index, "masked_body"]):
            all_chunks.append(chunk)
            owners.append(index)

    print(f"  {len(all_chunks):,} chunks in total")

    started = datetime.now(timezone.utc)
    scored = score_chunks(all_chunks, progress_every=BATCH_SIZE * 50)
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()

    rate = len(all_chunks) / elapsed if elapsed else 0
    print(f"  done in {elapsed / 60:.1f} min  ({rate:.1f} chunks/sec)")

    # Regroup chunk results under the article they belong to.
    by_row: dict = {}
    for index, result in zip(owners, scored):
        by_row.setdefault(index, []).append(result)

    aggregated = pd.DataFrame(
        [aggregate_document(by_row.get(index, [])) for index in df.index],
        index=df.index,
    )

    for column in aggregated.columns:
        df[f"finbert_{column}"] = aggregated[column]

    # Position of each chunk within its own article, counted in one pass.
    seen: dict = {}
    chunk_indices = []
    for owner in owners:
        position = seen.get(owner, 0)
        chunk_indices.append(position)
        seen[owner] = position + 1

    chunk_detail = pd.DataFrame(scored)
    chunk_detail.insert(0, "chunk_index", chunk_indices)
    chunk_detail.insert(0, "dedupe_key", [df.at[index, "dedupe_key"] for index in owners])

    return df, chunk_detail


def compare_with_vader(df: pd.DataFrame) -> None:
    """
    Put the two scorers side by side on the same articles.
    """
    both = df[df["finbert_score"].notna() & df["body_compound"].notna()]

    if both.empty:
        print("\nNo overlap with VADER scores - is this a VADER output file?")
        return

    print("\n" + "-" * 70)
    print("  FinBERT vs VADER")
    print("-" * 70)

    counts = df["finbert_label"].value_counts()
    total = int(counts.sum())
    print(f"  FinBERT labels ({total:,} scored)")
    for label in ("positive", "neutral", "negative"):
        n = int(counts.get(label, 0))
        print(f"    {label:<9} {n:>6,}  {n / total:6.1%}")

    # The dilution check that condemned the first aggregation. If neutral
    # share still climbs steeply with article length, the new scheme has
    # the same disease.
    scored_rows = df.dropna(subset=["finbert_score"]).copy()
    scored_rows["band"] = pd.qcut(
        scored_rows["finbert_chunks"], 4, labels=["shortest", "2", "3", "longest"],
        duplicates="drop",
    )
    print("\n  Length dilution check")
    summary = scored_rows.groupby("band", observed=True).agg(
        n=("finbert_score", "size"),
        median_chunks=("finbert_chunks", "median"),
        mean_abs_score=("finbert_score", lambda s: s.abs().mean()),
        pct_neutral=("finbert_label", lambda s: (s == "neutral").mean()),
        opinionated=("finbert_opinionated", "mean"),
    )
    print(summary.round(3).to_string())

    agree = (both["finbert_label"] == both["body_label"]).sum()
    print(f"\n  agree with VADER body label : {agree:,} of {len(both):,} ({agree / len(both):.1%})")
    print(f"  score correlation           : {both['finbert_score'].corr(both['body_compound']):+.3f}")

    print("\n  Where they disagree most (FinBERT negative, VADER positive):")
    clash = both[(both["finbert_label"] == "negative") & (both["body_label"] == "positive")]
    for _, row in clash.head(6).iterrows():
        print(f"    fb {row['finbert_score']:+.2f} / vader {row['body_compound']:+.2f}  {printable(row['clean_title'])[:62]}")

    print("\n  Where they disagree most (FinBERT positive, VADER negative):")
    clash = both[(both["finbert_label"] == "positive") & (both["body_label"] == "negative")]
    for _, row in clash.head(6).iterrows():
        print(f"    fb {row['finbert_score']:+.2f} / vader {row['body_compound']:+.2f}  {printable(row['clean_title'])[:62]}")


def main() -> None:
    df, source_name = load_latest_screened()

    # VADER was retired from the pipeline on 2026-08-24. FinBERT is the
    # reported metric and no longer carries a second opinion alongside it.
    #
    # Left commented rather than deleted so the comparison can be restored
    # by uncommenting this block and the compare_with_vader() call below.
    # If you do restore it, run vader_analysis first: without a fresh
    # sentiment_articles_*.csv this merges scores from whenever VADER last
    # ran, which for anything collected since would be all-NaN columns
    # riding along in the output looking like real data.
    #
    # vader_files = find_dated_files(SENTIMENT_DIR, "sentiment_articles_*.csv")
    # if vader_files:
    #     vader = pd.read_csv(vader_files[-1])
    #     keep = ["dedupe_key", "body_compound", "body_label"]
    #     if set(keep).issubset(vader.columns):
    #         df = df.merge(vader[keep].drop_duplicates("dedupe_key"), on="dedupe_key", how="left")
    #         print(f"  merged VADER scores from {vader_files[-1].name}")

    df, chunk_detail = add_finbert_scores(df)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = SENTIMENT_DIR / f"finbert_articles_{timestamp}.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    chunk_path = SENTIMENT_DIR / f"finbert_chunks_{timestamp}.csv"
    chunk_detail.to_csv(chunk_path, index=False, encoding="utf-8-sig")
    print(f"  chunk detail: {len(chunk_detail):,} rows -> {chunk_path.name}")

    # Retired with the merge above - compare_with_vader() reads
    # body_compound, which is no longer attached, so this would raise a
    # KeyError rather than degrade quietly. The function itself is kept.
    # compare_with_vader(df)

    print("\n" + "=" * 70)
    print(f"  Scored {len(df):,} rows from {source_name}")
    print(f"  Saved to {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
