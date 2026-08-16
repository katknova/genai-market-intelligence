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

It is deliberately conservative, because most of the work happened upstream:
`trafilatura` stripped navigation and adverts at extraction time, and the
scraper flattened the whitespace. Profiling found zero HTML entities and zero
stray newlines.

What remains is publisher furniture — newsletter prompts, "follow us",
copyright footers — and most of it sits *mid-article* rather than at the edges,
so it cannot be trimmed off the end. Each article is split into sentences and
only sentences matching an explicit pattern are dropped.

Two safeguards:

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
| `GenAI Pipeline - Daily` | every day, 09:00 | daily |
| `GenAI Pipeline - Weekly` | Mondays, 09:30 | weekly |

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
    module="src.sentiment.vader_analysis",
    group="weekly",
    description="Score article sentiment with VADER",
),
```

The remaining stages are already listed there, commented out, in the order
they should run. Nothing else needs changing — not the wrapper, not the
scheduled tasks.
