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
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"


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
    # Stages still to be written. Uncomment each as it lands.
    #
    # Stage(
    #     name="companies",
    #     module="src.preprocessing.detect_companies",
    #     group="weekly",
    #     description="Tag articles with the companies they mention",
    # ),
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
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", stage.module],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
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
