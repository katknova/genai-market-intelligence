# The pipeline

## Flow

The pipeline runs on two cadences.

|  | Daily | Weekly |
| --- | --- | --- |
| **Job** | Accumulate | Analyse |
| **Stages** | NewsAPI collection, Google News RSS collection, full-text scraping | Deduplicate, clean, sentiment analysis, dashboard update |
| **Reads** | The internet | The last 7 days of files |
| **Why this cadence** | NewsAPI's free tier has a daily cap, so a skipped day is allowance that cannot be recovered | The output is a weekly snapshot of sentiment, comparable week to week rather than an average that dilutes as the archive grows |

Deduplication has to be weekly: the same story is collected on several
different days, and duplicates only become visible once those days sit side
by side. Cleaning follows it so that only the articles that survive
deduplication are cleaned.

## Where the data lives

One folder per stage, so a folder's name tells you how far through the
process its contents are.

| Folder | Contents | Written by |
| --- | --- | --- |
| `data/article_sources/` | `newsapi_articles_*.csv`, `google_news_rss_articles_*.csv` | the collectors |
| `data/scraped/` | `scraped_articles_*.csv`, `deduplicated_articles_*.csv` | scraper, deduplicate |
| `data/processed/` | `cleaned_articles_*.csv` | clean |

`article_sources` is the only folder holding data as it arrived, which is why
none of them is called `raw`.

## The seven-day window

`SCRAPE_WINDOW_DAYS` in `src/settings.py` is the one number that defines the
shape of the dataset.

Each daily scrape writes only the articles it saw for the *first* time that
day, so each file is one day's new material. The weekly stage stacks the last
seven back into a full corpus. Articles older than the window stop being read;
nothing is deleted.

Both collectors look back seven days themselves, so most of what arrives on
any morning arrived yesterday too. The scraper checks each article's
`dedupe_key` against the previous seven files and skips anything already
settled — meaning its status is in `FINAL_STATUSES`. A timeout or a blocked
request is left unsettled on purpose, so the next day tries again.

## Article length

An article has to look plausible on **two** measures, set in `settings.py`:

| | Minimum | Maximum |
| --- | --- | --- |
| Words | 50 | 5,000 |
| Characters | 300 | 32,000 |

Failing either marks it `too_short` or `too_long`. Words are the meaningful
editorial unit — past 5,000 the extractor has grabbed a whole page rather than
one article. Characters catch what words miss: dense writing (one 4,986-word
press release ran to 38,164 characters), and text extracted without spaces,
which counts as a single word however large it is. `too_long` is tested first
for exactly that reason.

The thresholds are applied on the fetch path, but `deduplicate.py` re-applies
them to the whole window on every weekly run. Editing a threshold therefore
takes effect immediately, instead of leaking in over seven days as old files
age out.

## What cleaning does

`clean_text.py` adds `clean_title` (every row) and `clean_body` (scraped rows
only), leaving the originals in place.

It is deliberately conservative, because most of the work happened beforehand:
`trafilatura` stripped navigation and adverts at extraction time, and the
scraper flattened the whitespace. Profiling found zero HTML entities and zero
stray newlines.

What remains is publisher furniture: newsletter prompts, "follow us",
copyright footers, and most of it sits *mid-article* rather than at the edges,
so it cannot be trimmed off the end. Each article is split into sentences and
only sentences matching an explicit pattern are dropped.

Two added safeguards:

- HTML removal names specific tags (`<br>`, `</a>`, …) rather than matching
  `<...>` generally, because developer articles contain C# generics like
  `List<string>` that a blanket pattern would destroy.
- If the rules would remove more than `MAX_REMOVAL_RATIO` (40%) of an article,
  the original is kept and a warning printed.

`body_chars_removed` records how much each article changed; sorting by it
descending is the quickest way to spot a rule doing more than intended.

This is also the only stage that narrows the dataset. Every stage before it
flags rather than deletes, so decisions stay reversible; this is the last stop
before analysis, so it drops `too_long` rows and the five columns nothing
reads (`description`, `content`, `analysis_text`, `full_text`,
`deduplicated_at`). The deduplicated file upstream still holds everything.

## How the sentiment method was chosen

Body sentiment is the project's headline measure, so which scorer produces it
is a decision the write-up has to be able to defend. Two candidates were built
and run over the same 1,690 article bodies:

- **VADER**, a lexicon scorer, applied sentence by sentence and averaged.
  Scoring a whole article in one call saturates it — the compound score is a
  sum, so length alone drives it to an extreme, and 51% of bodies came out
  above 0.99 in absolute value before the change.
- **FinBERT** (`ProsusAI/finbert`), a transformer fine-tuned on financial
  news, applied over 300-word chunks with the document's direction taken from
  the non-neutral chunks only. Averaging probabilities across all chunks
  instead diluted long articles into neutrality — 94% neutral at seven or more
  chunks against 63% at one or two.

They agree on only 48% of bodies (score correlation +0.488), so at least one is
wrong about half the corpus, and no internal measurement can say which. The
same gap applies to the neutral band: body scores are labelled against a band
centred on **+0.15** rather than zero, because ordinary journalistic prose
carries more mildly positive words than negative ones, but that constant came
from the corpus median and so assumes the median article is genuinely neutral.

Both questions need human judgement, so they are settled by a hand-labelled
sample of 150 articles — 90 drawn at random, which is the only part that can
give an honest accuracy figure or calibrate the band, plus 60 drawn from the
cells where the two models disagree, which are too rare in a random draw to
learn from but are where the choice is actually decided.

That work lives in `tests/validation/`, deliberately outside `src/`: it runs
once, and only its *outcome* — the chosen scorer and the chosen centre —
belongs in the pipeline code. The sheet is blind, carrying no model score, and
`LABELLING_GUIDE.md` records the rules so the first article and the hundred and
fiftieth were judged the same way.

### The verdict

Measured on the 90 randomly sampled rows, against labels that came out 43
positive / 27 neutral / 20 negative:

| | accuracy | macro F1 |
|---|---|---|
| always guess "positive" | 47.8% | — |
| VADER (centre +0.15) | 41.1% | 0.402 |
| FinBERT | 51.1% | 0.531 |

VADER as configured is worse than a constant guess. FinBERT beats that
baseline, but the gap between the two models is **not statistically
significant** (McNemar χ² = 1.73 against the 3.84 needed for p<0.05), so the
accuracy figures do not by themselves justify a choice.

What does justify one is the shape of the errors. FinBERT gets the direction
outright backwards on 5 articles; VADER on 12. FinBERT's characteristic
failure is parking an opinionated article in neutral, which is recoverable and
measurable; VADER's is reporting the opposite of what an article says. For
market intelligence the second is much worse, and it is also the error least
sensitive to where the neutral boundary is drawn — a sign flip is wrong under
any definition.

**FinBERT is therefore the primary body scorer.**

### What the first sample could not settle

The neutral centre. Swept against those 90 labels the best value was +0.01,
against the frozen +0.15 — but removing the ten lowest-confidence rows moved
it to +0.16. Six defensible estimates came out of one sample depending on
which slice was used. That is a flat surface with competing peaks, not a
threshold with an answer.

The labelling guide was implicated: its first version called an article
positive if it "presented its subject favourably", which has no floor and
pulls mildly-favourable reporting into the positive class. Re-labelling 40
articles under a rewritten guide moved 45% of the positives to neutral.

## Calibrating the neutral centre

With six candidate answers available from one dataset, whoever picked the
slice picked the result. So the decision rule was **written down in advance**,
in `PRE_REGISTRATION.md`, before the data it applies to existed: macro F1, on
articles the labeller judged relevant, fitted on one random half of a fresh
sample and then scored once on the other half, with a required margin of 0.02
before the incumbent could be replaced.

The margin exists because changing the centre makes new weeks incomparable
with old ones. That is a real cost against a metric whose whole purpose is
week-to-week comparison, and it should be paid for with evidence rather than
with a rounding difference.

### The sample

176 articles drawn on 2026-08-21 from post-fix collection, labelled under
guide version 2. Of those, 133 were judged relevant by hand and 131 had a body
score, splitting into a tuning half of 67 and a reporting half of 64 — short
of the 75 per half planned, because 24% of screen-passed articles turned out
to be off topic against the 15% assumed.

The labels came out far better balanced than the first round: 23.7% positive,
43.5% neutral, 32.8% negative, against round one's 48% positive.

### The result

| | macro F1 on the reporting half |
|---|---|
| fitted centre +0.23 | 0.510 |
| incumbent centre +0.15 | 0.493 |
| difference | **+0.017**, against a required +0.020 |

**`BODY_SENTIMENT_CENTRE` stays at 0.15.** The challenger missed the margin by
0.003. With halves of 64 rather than 75 the noise band is wider than the
margin was set against, so this reads as *no evidence*, not as *nearly*. The
value of fixing the rule beforehand is precisely that "+0.017, so close" is
not available as an argument afterwards.

The informative part is the direction. Every earlier estimate sat **below**
0.15, between +0.01 and +0.16; the fit on clean labels landed at **+0.23,
above it**. Raising the bar for "positive" cut that class from 48% of articles
to 24%, and a scarcer positive class needs a higher threshold. The earlier
estimates were not measuring the corpus — they were measuring how generous the
first labelling guide had been.

### What else the sample produced

FinBERT's first genuinely held-out figures: **54.7% accuracy, 0.535 macro F1**
on 64 unseen articles, against a 48.4% majority-class baseline.

That comes with a caveat which is recorded here because it cuts against the
model choice. Across all 131 relevant rows the two models are **tied** —
FinBERT 0.466 macro F1, VADER 0.472. FinBERT's advantage on the reporting half
does not replicate on the full sample, so it sits inside noise. The case for
FinBERT rests on the *shape* of its errors, not on its accuracy.

Targeted sentiment was measured for the first time: only 1 article in 133 was
positive in tone about a party working against AI, with 4 more where AI was
incidental. Real, but rare enough to document rather than engineer around.

## Why VADER was retired

VADER left the pipeline on 2026-08-24. It is not deleted — `vader_analysis.py`
runs by hand, and the stage is commented out rather than removed in
`run_pipeline.py` — but nothing scheduled calls it.

On the held-out half it scored **48.4% accuracy against a 48.4% majority-class
baseline**: exactly level with a rule that reads nothing at all. It made 12
sign errors to FinBERT's 5, and sign errors are the ones a weekly average
cannot absorb — a positive scored neutral washes out of a mean, a negative
scored positive does not.

It was kept for a while as a confidence signal, on the basis that where the
two models agree the shared label is right more often. That effect is real and
replicates — agreement covers about 40% of articles and lifts accuracy by
roughly 9 points — but it was judged not worth a second scoring system in the
pipeline. Agreement with a scorer that performs at baseline is weak evidence
of correctness, and the `models_agree` column it would have justified was
never built.

`BODY_SENTIMENT_CENTRE` is retained at its calibrated 0.15 despite being
dormant, because the validation scripts import it and re-deriving it would
cost another 176 hand labels.

## Relevance screening

Labelling the sample turned up something the sample was not drawn to find:
**43% of the corpus was not about this project's subject at all** (n=90 random
rows, 95% CI 33–54%). Typhoons, Indian domestic politics, gaming laptop deals.

The cause was in the collectors. Both were sending multi-word search terms
unquoted, and neither API phrase-matches an unquoted query — only 35% of the
articles returned for `Data Centre` contained the phrase. The rest matched on
`centre` alone: a typhoon's centre, the Indian government ("the Centre"),
things taking centre stage. That one query was 86% off topic.

Three fixes, at three depths:

1. **Quoted phrases.** `utils/text.as_search_phrase()`, used by both collectors
   so they cannot drift apart. The `query` recorded on each row stays unquoted,
   since that is the topic label the analysis groups by.
2. **`GPU` dropped, replaced by `AI Chip`.** GPU matched correctly two thirds
   of the time and was still 52% off topic — the word belongs to consumer
   gaming as much as to AI infrastructure. Measured across the corpus it also
   added the least: 197 articles no other query reached, at the lowest topic
   density of any candidate tested.
3. **A topic-density screen** — `preprocessing/topic_relevance.py` — for what
   still gets through.

The screen counts topic-vocabulary mentions per 1,000 words. Articles a person
judged relevant carry a median of 14; off-topic ones carry 1. At a threshold of
8 it lifted relevance from 57% to 85% on the rows it was tuned on, and held at
83% on 60 rows it was not. It flags rather than deletes, and stores the raw
count and density alongside the verdict so the threshold stays re-derivable.

Its output agrees with the hand labels by an independent route: ranked by the
screen, `Data Centre` is the worst query (20% on topic) and `Generative AI` the
best (84%) — the same order the labels gave.

Two consequences worth stating plainly:

- **Google News RSS contributes zero analysable articles.** All 1,814 of its
  rows are `unscrapeable`, because RSS returns redirect links rather than
  article URLs. 45% of what the pipeline collects never reaches analysis, and
  no screen can fix that.
- **`BODY_SENTIMENT_CENTRE = 0.15` was calibrated on a 43%-contaminated
  corpus** and needs re-deriving once the cleaner input is stable — not before.

## Running by hand

```bash
python run_pipeline.py --list              # show the stages
python run_pipeline.py --group daily       # collectors + scraper
python run_pipeline.py --group weekly      # the analysis
python run_pipeline.py --only scrape       # one stage
python run_pipeline.py --group daily --skip newsapi
```

Each stage runs in its own process, so one failure does not stop the rest.
Every run appends to `logs/<group>_<date>.log`, and the process exits non-zero
if any stage failed.

## The scheduled tasks

| Task | When | Group |
|---|---|---|
| `GenAI Pipeline - Daily` | every day, 12:00 | daily |
| `GenAI Pipeline - Weekly` | Mondays, 12:30 | weekly |

Midday, because that is when the machine is reliably awake *and* online. An
earlier 09:00 trigger fired while the laptop was asleep, and
`StartWhenAvailable` then ran the catch-up the instant it woke — before the
network was ready, which cost a full day's collection.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1
powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1 -DailyTime "07:30"
powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1 -Unregister

Start-ScheduledTask -TaskName "GenAI Pipeline - Daily"     # run one now
Get-ScheduledTask -TaskName "GenAI Pipeline*" | Get-ScheduledTaskInfo
```

To change a time, edit the defaults in `scripts/register_tasks.ps1` and run it
again — it replaces the existing tasks rather than adding duplicates.

**Run it from the project folder.** The script takes the project path from
wherever it happens to live, and that absolute path is stored in the Windows
task database, not in this repo. Running it from a copy of the project points
the schedule at that copy.

Both tasks use `StartWhenAvailable`, so a run missed because the machine was
asleep happens as soon as it wakes.

`run_pipeline.cmd` calls the conda environment's `python.exe` by absolute path
rather than using `conda activate`. Scheduled tasks start from a bare
environment with no conda on `PATH` — the usual reason a job that works in a
terminal does nothing overnight. If the environment moves, update `PYTHON` at
the top of that file.

## Adding a stage

Add one entry to `STAGES` in `run_pipeline.py`:

```python
Stage(
    name="sentiment",
    module="src.sentiment.finbert_analysis",
    group="weekly",
    description="Score article sentiment with FinBERT",
),
```

The remaining stages are already listed there, commented out, in the order
they should run. Nothing else needs changing — not the wrapper, not the
scheduled tasks.

Two entries in that list are commented out for different reasons, and the
distinction matters. `companies` and `dashboard` are **not yet written**.
`sentiment` pointing at `vader_analysis` is **retired** — it is kept as a
record of a decision, not as work outstanding, and uncommenting it would put
back a scorer that was measured and dropped.
