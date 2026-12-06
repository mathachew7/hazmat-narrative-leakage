# Data

## Source
- Data Liberation Project, "phmsa-hazmat-incident-reports": https://github.com/data-liberation-project/phmsa-hazmat-incident-reports
- Files: `data/fetched/YYYY-MM.csv` (DOT Form 5800.1 hazmat incident reports fetched from PHMSA's public incident search), downloaded read-only from raw.githubusercontent.com.
- Pinned commit: `45a8327f3991dc1e32c997cf228cc26c36dad398` (committer date 2025-07-26T18:27:44Z, read from the GitHub API on 2026-12-06 UTC).
- Download time: 2026-12-06T01:45:14Z (UTC), recorded in `data/download_time_utc.txt`.
- Months present and used: 2010-01 through 2025-07 (187 files, 316,975 rows).
  The repository lists 655 monthly files from 1971-01 to 2025-07; no month after 2025-07 exists at this commit.
- Per-file SHA-256, byte size, column count and row count: `results/p0_files.csv`.

## Terms
- The repository README states that the raw data files in `data/fetched` are public domain; repository code is MIT and other data CC BY-SA 4.0.
- Only raw files from `data/fetched` are used.

## Re-download
```
SHA=45a8327f3991dc1e32c997cf228cc26c36dad398
for m in 2010-01 ... 2025-07; do curl -sfLO https://raw.githubusercontent.com/data-liberation-project/phmsa-hazmat-incident-reports/$SHA/data/fetched/$m.csv; done
```
Then compare checksums with `results/p0_files.csv`.

## Release limits
- Released result files hold report numbers, classes, flags and derived tables only.
- No contact or preparer fields are read except Carrier Reporter Name, which is used only to build fold groups and is not written to `results/`.
- Narratives appear only in `results/packets/packet_pass_*.csv`, which are internal labeling packets and are not part of any public release.

## Not used
- The mirror's currency relative to PHMSA's live tool is not verified; the paper states the months present.
- PHMSA's "Guide for Preparing Hazardous Materials Incident Reports" was not available to the pipeline; L0 rules use the cause-code description strings only.
