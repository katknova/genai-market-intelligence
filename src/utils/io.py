"""
Shared helpers for finding and loading the pipeline's dated CSV files.

Every stage writes files stamped `_YYYYMMDD_HHMMSS.csv`, and several stages
need the same thing from them: "give me the files from the last N days".
Keeping that in one place means the daily scraper and the weekly analysis
agree on where the window starts.
"""

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Matches the _YYYYMMDD_HHMMSS stamp every stage puts in its filenames.
FILENAME_TIMESTAMP = re.compile(r"_(\d{8}_\d{6})\.csv$")


def parse_file_timestamp(path: Path) -> datetime | None:
    """
    Reads the run time out of a CSV's filename.

    Files are named like `newsapi_articles_20260806_115526.csv`. 
    Using the filename is more reliable than the file's modified date.
    """
    match = FILENAME_TIMESTAMP.search(path.name)
    if not match:
        return None

    stamp = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    return stamp.replace(tzinfo=timezone.utc)


def find_dated_files(
    directory: Path,
    pattern: str,
    max_age_days: int | None = None,
) -> list[Path]:
    """
    Lists files matching `pattern`, oldest first, optionally limited by age.

    Files whose name carries no parseable timestamp are kept rather than
    discarded: a file we cannot date is more likely to be one worth investigating 
    rather than dropping.
    """
    paths = sorted(directory.glob(pattern))

    if max_age_days is None:
        return paths

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    kept = []

    for path in paths:
        stamped = parse_file_timestamp(path)
        if stamped is None or stamped >= cutoff:
            kept.append(path)

    return kept


def find_files_from_today(directory: Path, pattern: str) -> list[Path]:
    """
    Lists files matching `pattern` that were written today (UTC).

    Used by the daily scraper so it only looks at the collection run
    that just happened, rather than rebuilding the whole week.
    """
    today = datetime.now(timezone.utc).date()

    return [
        path
        for path in sorted(directory.glob(pattern))
        if (stamped := parse_file_timestamp(path)) is not None
        and stamped.date() == today
    ]


def load_and_concat(paths: list[Path], label: str = "rows") -> pd.DataFrame:
    """
    Read several CSVs and stack them into one frame, reporting as it goes.

    Returns an empty frame if `paths` is empty, so callers can decide for
    themselves whether "nothing found" is an error or a normal quiet day.
    """
    if not paths:
        return pd.DataFrame()

    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        print(f"  Loaded {len(frame):>5} {label} from {path.name}")
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)
