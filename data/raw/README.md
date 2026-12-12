# Raw Data Directory

Large CSV files are intentionally excluded from Git (`.gitignore`).

Place the three historical Kaggle Version 1 CSV files here (or set `AAC_DATA_DIR` to their folder), or let `notebooks/Austin_Animal_Center_EDA.ipynb` / `src/data_loader.py` download and verify them automatically via SHA-256:

- `aac_intakes_outcomes.csv`
- `aac_intakes.csv`
- `aac_outcomes.csv`

Optional July 2024 mirror CSVs (used only for the late-window right-censoring check in §1.6):

- `Austin_Animal_Center_Intakes_20240701.csv`
- `Austin_Animal_Center_Outcomes_20240701.csv`
