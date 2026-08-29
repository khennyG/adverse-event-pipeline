"""Download FAERS quarterly extract files from the FDA archive.

The FDA publishes FAERS as quarterly ZIP archives of ASCII files at
https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html. The URL
pattern changed when AERS became FAERS in 2012Q4:

    legacy  (2004Q1-2012Q3):  .../Exports/aers_ascii_{year}q{q}.zip
    modern  (2012Q4-present): .../Exports/faers_ascii_{year}Q{q}.zip

The FDA server occasionally serves either casing, so the downloader tries
both. Downloads are streamed to a .part file and renamed on completion, so
an interrupted run never leaves a truncated ZIP that a later parse would
silently misread.

Usage:
    python scripts/download_faers.py --quarters 2024Q1 2024Q2
    python scripts/download_faers.py --start 2023Q1 --end 2024Q4
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import click
import httpx
from loguru import logger

BASE_URL = "https://fis.fda.gov/content/Exports"
CHUNK_SIZE = 1 << 20  # 1 MiB

# First quarter published under the modern FAERS name.
FAERS_CUTOVER = (2012, 4)


def candidate_urls(year: int, quarter: int) -> list[str]:
    """Return download URL candidates for a quarter, most likely first."""
    if (year, quarter) >= FAERS_CUTOVER:
        stems = [f"faers_ascii_{year}Q{quarter}", f"faers_ascii_{year}q{quarter}"]
    else:
        stems = [f"aers_ascii_{year}q{quarter}", f"aers_ascii_{year}Q{quarter}"]
    return [f"{BASE_URL}/{stem}.zip" for stem in stems]


def parse_quarter(q: str) -> tuple[int, int]:
    """Parse '2024Q1' into (2024, 1), validating the range."""
    q = q.strip().upper()
    if len(q) != 6 or q[4] != "Q" or not q[:4].isdigit() or q[5] not in "1234":
        raise click.BadParameter(f"Quarter must look like 2024Q1, got {q!r}")
    year, quarter = int(q[:4]), int(q[5])
    if year < 2004:
        raise click.BadParameter("FAERS quarterly extracts start at 2004Q1")
    return year, quarter


def quarter_range(start: str, end: str) -> list[str]:
    """Expand an inclusive quarter range: 2023Q3..2024Q1 -> [2023Q3, 2023Q4, 2024Q1]."""
    (y0, q0), (y1, q1) = parse_quarter(start), parse_quarter(end)
    if (y0, q0) > (y1, q1):
        raise click.BadParameter("--start must not be after --end")
    out = []
    y, q = y0, q0
    while (y, q) <= (y1, q1):
        out.append(f"{y}Q{q}")
        q += 1
        if q == 5:
            y, q = y + 1, 1
    return out


def download_quarter(quarter: str, dest_dir: Path, force: bool = False) -> Path | None:
    """Download one quarter's ZIP if not already present and valid.

    Returns the path to the ZIP, or None if every candidate URL failed.
    """
    year, q = parse_quarter(quarter)
    dest = dest_dir / f"faers_ascii_{year}Q{q}.zip"

    if dest.exists() and not force:
        if zipfile.is_zipfile(dest):
            logger.info(f"{quarter}: already downloaded ({dest.stat().st_size >> 20} MiB)")
            return dest
        logger.warning(f"{quarter}: existing file is not a valid ZIP, re-downloading")
        dest.unlink()

    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".zip.part")

    for url in candidate_urls(year, q):
        logger.info(f"{quarter}: fetching {url}")
        try:
            with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as resp:
                if resp.status_code != 200:
                    logger.warning(f"{quarter}: HTTP {resp.status_code} from {url}")
                    continue
                content_type = resp.headers.get("content-type", "")
                if "zip" not in content_type and "octet" not in content_type:
                    logger.warning(f"{quarter}: unexpected content-type {content_type!r}")
                    continue
                written = 0
                with open(part, "wb") as f:
                    for chunk in resp.iter_bytes(CHUNK_SIZE):
                        f.write(chunk)
                        written += len(chunk)
                logger.info(f"{quarter}: downloaded {written >> 20} MiB")
        except httpx.HTTPError as e:
            logger.warning(f"{quarter}: request failed: {e}")
            continue

        if part.exists() and zipfile.is_zipfile(part):
            part.rename(dest)
            return dest
        logger.warning(f"{quarter}: downloaded file failed ZIP validation, trying next URL")
        part.unlink(missing_ok=True)

    logger.error(f"{quarter}: all download attempts failed")
    return None


@click.command()
@click.option("--quarters", "-q", multiple=True, help="Explicit quarters, e.g. -q 2024Q1 -q 2024Q2")
@click.option("--start", default=None, help="Start of inclusive quarter range")
@click.option("--end", default=None, help="End of inclusive quarter range")
@click.option(
    "--dest",
    type=click.Path(path_type=Path),
    default=Path("data/raw/faers"),
    help="Destination directory",
)
@click.option("--force", is_flag=True, help="Re-download even if the file exists")
def main(quarters: tuple[str, ...], start: str | None, end: str | None, dest: Path, force: bool):
    """Download FAERS quarterly extracts from the FDA archive."""
    if quarters and (start or end):
        raise click.UsageError("Use either --quarters or --start/--end, not both")
    if start and end:
        wanted = quarter_range(start, end)
    elif quarters:
        wanted = [q.upper() for q in quarters]
    else:
        raise click.UsageError("Specify --quarters or --start/--end")

    failures = []
    for quarter in wanted:
        if download_quarter(quarter, dest, force=force) is None:
            failures.append(quarter)

    if failures:
        logger.error(f"Failed quarters: {', '.join(failures)}")
        sys.exit(1)
    logger.info(f"All {len(wanted)} quarter(s) downloaded to {dest}")


if __name__ == "__main__":
    main()
