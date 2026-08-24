"""
Run the pipeline's stages in order, on a schedule or by hand.

The pipeline splits in two. The *daily* group collects news and scrapes
whatever is new, keeping the NewsAPI allowance topped up every day. The
*weekly* group turns the past seven days of that into the analysis, so the
findings read as a weekly recap rather than a slowly diluting average.

Adding a stage means adding one line to STAGES below. Nothing else - not
the scheduled tasks, not the wrapper script - needs to change.

Examples
--------
    python run_pipeline.py --group daily
    python run_pipeline.py --group weekly
    python run_pipeline.py --only scrape
    python run_pipeline.py --group daily --skip newsapi
    python run_pipeline.py --list
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"

# Print UTF-8 whatever we are attached to, and never die trying.
#
# The wrappers set PYTHONIOENCODING and this process sets it for the stages
# it spawns, but neither covers `python run_pipeline.py` typed straight into
# a shell with its output redirected - there stdout falls back to the ANSI
# codepage and any character outside it raises UnicodeEncodeError. That took
# down a FinBERT run on 2026-08-24, and not on an article title: Hugging
# Face's "Loading weights" progress bar is drawn with block characters that
# cp1252 has no room for.
#
# errors="replace" is the important half. Encoding is a display concern, and
# a mangled character in a console line is a trivial cost next to a pipeline
# run aborting three stages in.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


class Stage:
    """
    One runnable step of the pipeline.

    `module` is run with `python -m`, in its own process. Isolating stages
    this way means a crash in one - a network wobble in the scraper, say -
    leaves the others free to run, and each gets its own exit code.
    """

    def __init__(self, name: str, module: str, group: str, description: str):
        self.name = name
        self.module = module
        self.group = group
        self.description = description


# The pipeline, in execution order. `group` decides which schedule a stage
# belongs to; stages with group "weekly" are skipped by the daily run.
STAGES = [
    Stage(
        name="newsapi",
        module="src.data_collection.newsapi_collector",
        group="daily",
        description="Collect articles from NewsAPI",
    ),
    Stage(
        name="googlenews",
        module="src.data_collection.google_news_rss_collector",
        group="daily",
        description="Collect articles from Google News RSS",
    ),
    Stage(
        name="scrape",
        module="src.scraping.article_scraper",
        group="daily",
        description="Fetch full text for articles seen for the first time today",
    ),
    Stage(
        name="deduplicate",
        module="src.preprocessing.deduplicate",
        group="weekly",
        description="Flag duplicate stories across the last seven days",
    ),
    Stage(
        name="clean",
        module="src.preprocessing.clean_text",
        group="weekly",
        description="Normalise article text for analysis",
    ),
    Stage(
        name="relevance",
        module="src.preprocessing.topic_relevance",
        group="weekly",
        description="Flag which articles are actually about the subject",
    ),
    Stage(
        name="sentiment",
        module="src.sentiment.finbert_analysis",
        group="weekly",
        description="Score article sentiment with FinBERT",
    ),
    # Stages still to be written. Uncomment each as it lands.
    #
    # Stage(
    #     name="companies",
    #     module="src.preprocessing.detect_companies",
    #     group="weekly",
    #     description="Tag articles with the companies they mention",
    # ),
    # RETIRED 2026-08-24, not pending. VADER is deliberately out of the
    # pipeline - this is not a stage waiting to be finished.
    #
    # The 176-article calibration sample found it level with a
    # majority-class baseline on the held-out half (48.4% against 48.4%),
    # and it made 12 sign errors against FinBERT's 5. Sign errors are what
    # a weekly average cannot absorb, so FinBERT is the reported metric and
    # VADER adds nothing worth the second number. The agreement-as-
    # confidence idea was dropped with it: agreement with an untrustworthy
    # scorer is not evidence.
    #
    # src/sentiment/vader_analysis.py is untouched and still runnable by
    # hand. Uncommenting the block below puts it back, but two things need
    # doing with it rather than just removing the hashes: rename it, since
    # `sentiment` is now the live FinBERT stage above and two stages cannot
    # share a name, and re-check BODY_SENTIMENT_CENTRE, last calibrated on
    # 2026-08-22 and frozen at +0.15.
    #
    # Stage(
    #     name="sentiment",
    #     module="src.sentiment.vader_analysis",
    #     group="weekly",
    #     description="Score article sentiment with VADER",
    # ),
    # Stage(
    #     name="dashboard",
    #     module="src.visualization.dashboard_data",
    #     group="weekly",
    #     description="Build the aggregates the dashboard reads",
    # ),
]


def open_log(group: str):
    """
    Open today's log file for appending.

    One file per group per day. Scheduled runs have no console to watch, so
    the log is the only record of what happened - and keeping the daily and
    weekly runs apart makes a failed week easy to find.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")

    return open(LOGS_DIR / f"{group}_{stamp}.log", "a", encoding="utf-8")


def emit(line: str, log) -> None:
    """
    Write a line to both the console and the log file.
    """
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def run_stage(stage: Stage, log) -> tuple[bool, float]:
    """
    Run one stage as its own process, streaming its output into the log.

    Returns whether it succeeded and how long it took.
    """
    emit(f"\n{'=' * 70}", log)
    emit(f"  {stage.name}  -  {stage.description}", log)
    emit(f"{'=' * 70}", log)

    started = time.monotonic()

    # `-u` keeps the child's output unbuffered so the log stays in step with
    # what actually happened, even if the stage is killed part-way through.
    #
    # PYTHONIOENCODING is what stops a stage dying on an article title. The
    # `encoding="utf-8"` below governs how this process DECODES what the
    # child sends; it says nothing about how the child ENCODES it. Writing
    # to a pipe on Windows, the child defaults to the ANSI codepage
    # (cp1252), so printing a title containing anything outside it raises
    # UnicodeEncodeError inside the stage and takes the run down. It bit
    # vader_analysis on 2026-08-21 in its face-validity report.
    #
    # That failure is data-dependent - it needs such a title to land in the
    # eight most extreme articles of the week - so it appears intermittently
    # rather than reproducibly, which is the worst way for it to appear.
    # Forcing the child to UTF-8 makes both ends agree.
    child_env = dict(os.environ)
    child_env["PYTHONIOENCODING"] = "utf-8"

    # Progress bars are for terminals. Streamed into a log file they arrive
    # as thousands of redraw lines, burying the output that matters, and
    # they are drawn with block characters that caused the encoding failure
    # above. The stage still prints its own progress.
    child_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    process = subprocess.Popen(
        [sys.executable, "-u", "-m", stage.module],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env,
    )

    for line in process.stdout:
        emit(line.rstrip(), log)

    code = process.wait()
    elapsed = time.monotonic() - started

    if code == 0:
        emit(f"\n  [ok] {stage.name} finished in {elapsed:.1f}s", log)
    else:
        emit(f"\n  [FAILED] {stage.name} exited with code {code} after {elapsed:.1f}s", log)

    return code == 0, elapsed


def select_stages(args) -> list[Stage]:
    """
    Work out which stages this invocation should run.
    """
    if args.only:
        chosen = [s for s in STAGES if s.name in args.only]
        missing = set(args.only) - {s.name for s in chosen}
        if missing:
            raise SystemExit(f"Unknown stage(s): {', '.join(sorted(missing))}")
        return chosen

    chosen = [s for s in STAGES if args.group == "all" or s.group == args.group]

    if args.skip:
        chosen = [s for s in chosen if s.name not in args.skip]

    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=["daily", "weekly", "all"],
        default="daily",
        help="Which schedule's stages to run (default: daily)",
    )
    parser.add_argument("--only", nargs="+", metavar="STAGE", help="Run just these stages")
    parser.add_argument("--skip", nargs="+", metavar="STAGE", help="Leave these stages out")
    parser.add_argument("--list", action="store_true", help="Show the stages and exit")
    args = parser.parse_args()

    if args.list:
        for stage in STAGES:
            print(f"  {stage.name:<14} [{stage.group:<6}] {stage.description}")
        return 0

    stages = select_stages(args)

    if not stages:
        print("No stages selected.")
        return 0

    group_label = "only" if args.only else args.group

    with open_log(group_label) as log:
        started_at = datetime.now(timezone.utc)
        emit(f"\n{'#' * 70}", log)
        emit(f"# Pipeline run ({group_label}) - {started_at.isoformat(timespec='seconds')}", log)
        emit(f"# Stages: {', '.join(s.name for s in stages)}", log)
        emit(f"{'#' * 70}", log)

        results = []
        for stage in stages:
            ok, elapsed = run_stage(stage, log)
            results.append((stage, ok, elapsed))

        failed = [stage.name for stage, ok, _ in results if not ok]
        total = sum(elapsed for _, _, elapsed in results)

        emit(f"\n{'#' * 70}", log)
        emit(f"# Summary - {total:.1f}s total", log)
        for stage, ok, elapsed in results:
            emit(f"#   {'ok    ' if ok else 'FAILED'}  {stage.name:<14} {elapsed:>7.1f}s", log)
        emit(f"{'#' * 70}\n", log)

        # A non-zero exit is what makes a silent failure visible: Task
        # Scheduler records it as the task's "last result", and GitHub
        # Actions marks the run red.
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
