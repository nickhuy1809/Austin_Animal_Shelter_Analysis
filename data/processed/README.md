# Processed Data Directory

Cleaned and intermediate tables (e.g., `aac_intakes_outcomes_clean.csv`, `aac_swapped_suspects.csv`, `aac_duplicate_conflicts.csv`) are excluded from Git because of file size.

Running `notebooks/Austin_Animal_Center_EDA.ipynb` reproduces all cleaned cohorts and audit outputs locally. If you place an exported `aac_intakes_outcomes_clean.csv` in `data/processed/`, `ml_web_app/train_model.py` detects it automatically.
