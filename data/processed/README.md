# Processed Data Directory

Cleaned and intermediate tables (e.g., `aac_intakes_outcomes_clean.csv`, `aac_swapped_suspects.csv`, `aac_duplicate_conflicts.csv`) are excluded from Git because of file size.

Running `notebooks/AAC_Phan_Tich_Numeric.ipynb` or `notebooks/Austin_Animal_Center_EDA.ipynb` reproduces the cleaned datasets locally. When `aac_intakes_outcomes_clean.csv` is saved in `data/processed/`, `ml_web_app/train_model.py` detects it automatically.
