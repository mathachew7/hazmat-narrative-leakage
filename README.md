# hazmat-narrative-leakage

Code for an evaluation study of cause classifiers on U.S. hazardous materials incident reports (DOT Form 5800.1, PHMSA).

The study asks how much a random train/test split overstates a narrative classifier's agreement with the coded failure cause, compared with time-forward and carrier-grouped splits, and how often the narrative supports the coded cause at all.

## Data
Public incident reports mirrored by the Data Liberation Project, pinned to one commit.
See `code/DATA.md` for the source, the pinned commit, checksums and the re-download command.
No raw data or narratives are stored in this repository.

## Layout
- `code/common.py`, `code/metrics.py`: loading, class mapping, metrics and intervals.
- `code/p0_files.py` to `code/p3_rq1.py`: file inventory, one record per report, count reconciliation, narrative census.
- `code/p4_baselines.py`, `code/p5_models.py`: keyword rules, majority baseline, TF-IDF logistic regression and complement naive Bayes under random and carrier-grouped folds.
- `code/p6_flags.py`, `code/packets.py`, `code/p8_rq3.py`: candidate flags, blind reference packets and scoring.
- `code/neardup.py`: near-duplicate narrative clusters.
- `code/clean_split.py`: carrier- and duplicate-aware fold assignment for any table with a text column and a group column.
- `code/tests/`: unit tests.

The remaining analysis stages will be added in later commits.

## Requirements
Python 3.11 and the packages in `requirements.txt`.

## License
MIT for the code. The raw incident files are public domain as stated by the source mirror.
