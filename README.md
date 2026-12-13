# Austin Animal Center — Shelter Intakes, Outcomes & Long-Stay Triage

**CSC17104 — Programming for Data Science (Final Project)**  
End-to-end data provenance audit, exploratory analysis, statistical inference, intake-time Machine Learning triage (§4.6), and interactive FastAPI demo on Austin Animal Center shelter records.

---

## 1. Team Members, Student IDs & Task Breakdown

> All **8 analytical questions (§4.1–§4.8)** are answered in depth (exceeding the minimum 6-question threshold for a 3-member group).

| Member | Student ID | Questions Owned | Primary Responsibilities |
|---|---|---|---|
| **Cao Tấn Hoàng Huy** | `23127051` | **§4.6 (ML), §4.7, §4.8** | Notebook integration, data-source reconciliation, project overview, and ML modeling |
| **Tạ Bỉnh Phong** | `24127100` | **§4.4, §4.5** | Numerical EDA & data quality audit (§§1.3–1.6, §2), §4.6 validation support & interactive web demo (`ml_web_app/`) |
| **Dư Hoài Phúc** | `24127104` | **§4.1, §4.2, §4.3** | Categorical EDA (§3) and stray pathway / linkage analysis |

---

## 2. Repository Structure

```text
Austin_Animal_Shelter_Analysis/
├── README.md                              # Project documentation, ownership, findings & setup guide
├── environment.yml                        # Conda environment specification (notebooks + web demo)
├── requirements.txt                       # Pip package list for notebook execution
├── LLM_USAGE.md                           # Transparent log of LLM usage per CSC17104 §6
├── data/
│   ├── raw/                               # Raw Kaggle / Austin CSVs (excluded from Git; see data/raw/README.md)
│   └── processed/                         # Cleaned & audit CSVs (excluded from Git; see data/processed/README.md)
├── src/                                   # Reusable Python modules (data loader, plotting, §4.6 ML pipeline)
│   ├── __init__.py
│   ├── data_loader.py
│   ├── plotting.py
│   └── ml_pipeline.py
├── notebooks/
│   └── Austin_Animal_Center_EDA.ipynb     # Main end-to-end notebook (Collection, EDA, §4.1–§4.8, Conclusion, Reflections)
├── ml_web_app/                            # Interactive FastAPI + Chart.js web demo for §4.6 long-stay triage
│   ├── app.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── run_app.ps1
│   ├── artifacts/
│   └── static/
└── slides.pdf                             # Presentation deck (placed at root before final presentation)
```

---

## 3. Dataset Description, Sources, License & Related Public Work

- **Subject & Operational Context:** Administrative intake and outcome event logs from **Austin Animal Center (AAC)**, the largest no-kill municipal shelter in the United States. Records capture arrival routes (`Stray`, `Owner Surrender`, `Public Assist`, `Euthanasia Request`), animal attributes (species, intake age, sex/sterilization, breed, coat color), and recorded exits (`Adoption`, `Transfer`, `Return to Owner`, `Euthanasia`, etc.).
- **Primary Sources & Publication Dates:**
  1. **City of Austin Open Data Portal:** Legacy administrative event tables ([Intakes `wter-evkm`](https://data.austintexas.gov/d/wter-evkm) · [Outcomes `9t4d-g238`](https://data.austintexas.gov/d/9t4d-g238)) whose recorded events span from **October 2013** through **May 5, 2025**; on the official City portal, the **Intakes** dataset was created in **2015** and the **Outcomes** dataset was created in **2016**.
  2. **Primary Snapshot Used (Kaggle Version 1):** Aaron Schlegel's [**Austin Animal Center Shelter Intakes and Outcomes**](https://www.kaggle.com/datasets/aaronschlegel/austin-animal-center-shelter-intakes-and-outcomes), published **April 2018** (`aac_intakes_outcomes.csv` with **79,672 rows × 41 columns**, plus standalone `aac_intakes.csv` and `aac_outcomes.csv`, covering Oct 2013 – Mar 2018 intakes and outcomes into Apr 3, 2018).
  3. **Auxiliary Validation Mirror (July 2024):** Pinned mirror of later City exports ([KathrynMercer/Austin-Animal-Center-Data](https://github.com/KathrynMercer/Austin-Animal-Center-Data/tree/b4b074e27e47c91ce47b59f9798714d1efd8a350)), exported **July 1, 2024**, used exclusively in §1.6 to verify March 2018 right-censoring.
- **License:** Legacy City of Austin portal records carry a **Public Domain** ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)) designation; Kaggle v1 API metadata lists `"Database: Open Database, Contents: © Original Authors"`.
- **Motivation:** We selected this dataset because it supports high-impact operational shelter decisions (foster capacity, long-stay triage, post-exit support) while exhibiting authentic data engineering challenges—reversed timestamps, key conflicts, reverse-chronological sequence counters, and late-window censoring—not found in toy datasets.
- **Declared Related Public Work & How Our Analysis Differs:**
  - Aaron Schlegel's [blog walkthrough](https://aaronschlegel.me/intake-outcome-austin-animal-center-analysis.html) and Kaggle dataset [Austin Animal Center Shelter Outcomes](https://www.kaggle.com/datasets/aaronschlegel/austin-animal-center-shelter-outcomes-and).
  - **How our work differs:** Instead of trusting `aac_intakes_outcomes.csv` directly, we audit it against standalone event tables and the July 2024 mirror—uncovering **497** reversed timestamp pairs and **179** late-exiting March 2018 stays—enforce animal-ID clustered bootstraps, pair adopted-only waits with full-cohort day-30/day-60 incidence, and evaluate ML (§4.6) strictly without post-intake leakage using a 30-day temporal embargo, unseen-ID test split, and a 38-week equal-budget simulation.

---

## 4. List of Analytical Questions (§4.1–§4.8)

| Section | Question | Owner | Depth / ML Method |
|---|---|---|---|
| **§4.1** | How do exit pathways and adoption rates differ for cats and dogs? | Dư Hoài Phúc (`24127104`) | D4, D5, D6 |
| **§4.2** | What outcomes are recorded within 30 and 60 days of stray intake? | Dư Hoài Phúc (`24127104`) | D1, D3, D6 |
| **§4.3** | Among resolved stray episodes, how common are long stays and which outcomes follow? | Dư Hoài Phúc (`24127104`) | D3, D5, D6 |
| **§4.4** | How do age and coat color relate to adoption wait and adoption by day 30 or 60? | Tạ Bỉnh Phong (`24127100`) | D3, D4, D5, D6 |
| **§4.5** | How does recorded readmission to AAC vary by exit pathway and adoption subtype? | Tạ Bỉnh Phong (`24127100`) | D1–D5 |
| **§4.6** | **ML:** Can intake-only information rank episodes likely to exceed 30 days? | Cao Tấn Hoàng Huy (`23127051`) | Time-embargoed CV, unseen-ID test, Pipeline, AP/PR, 38-week simulation |
| **§4.7** | How much elapsed follow-up comes from stray episodes over 30 days? | Cao Tấn Hoàng Huy (`23127051`) | D3, D5, D6 |
| **§4.8** | Which months had the highest intake of stray kittens under eight weeks? | Cao Tấn Hoàng Huy (`23127051`) | D2, D3, D6 |

---

## 5. Key Findings

1. **Hidden Late-Window Censoring & Simpson-like Sign Reversals (Most Surprising Findings):** Roughly **1 in 5** March 2018 stray intake keys are missing from the published linked file; checking the July 2024 export confirmed **179 of 207** missing IDs exited after the April 3, 2018 cutoff (**128** staying >30 days). Meanwhile, pooled age–stay correlation is near zero (`ρ = -0.0047`), masking opposite within-group trends (`Cat · Adoption ρ = -0.334` vs. `Cat · Transfer ρ = +0.508`).
2. **Long-Stay Time Concentration (§4.7):** Among resolved stray-cat episodes, **22.3%** exceeded 30 days yet accounted for **73.0%** of elapsed follow-up days capped at 60 per episode.
3. **Coat Color & Age Disparities in Adoption (§4.4):** Adopted solid-black cats waited **+6.02** age-adjusted days longer than non-black cats, and across all eligible intakes had **−4.96 percentage points** lower day-60 adoption incidence (95% ID bootstrap −6.49 to −3.48 pp).
4. **Post-Exit AAC Readmission & Kitten Seasonality (§§4.5, 4.8):** Standardized 180-day AAC readmission rates were **10.9%** after Return to Owner and **10.1%** after Adoption (**4.5%** Foster vs. **10.5%** blank subtype), versus **1.9%** after Transfer (AAC-only visibility). From 2014–2017, **11,646** stray kittens <8 weeks entered AAC; **May** led in 3/4 years (median **574** intakes, **18.5/day**), with **48.2%** concentrated in May–July.
5. **Intake-Only ML Screening & Weekly Operational Triage (§4.6):** On **11,773** unseen test IDs (**16.9%** positive rate), `HistGradientBoosting` achieved **AP 0.402** vs. `LogisticRegression` (**0.305**) and `DummyClassifier` (**0.169**). In a 38-week equal-budget live simulation (**1,832** alerts at 15% weekly quota), the global model detected **975** long stays vs. **900** under the `Species × Age` rule (**+75** gain; 95% block-bootstrap **+23 to +121**).

---

## 6. How to Run the Project

### Step 1 — Create the Environment

**Option A: Conda (`environment.yml`, Python 3.10 with pinned `scikit-learn==1.7.2` matching `ml_web_app` artifacts)**
```bash
conda env create -f environment.yml
conda activate aac-ds-env
```

**Option B: Python `venv` + `requirements.txt` (exact pinned Windows CPython 3.14 snapshot used for saved outputs)**
```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 2 — Obtain the Dataset
- **Automatic:** Running `notebooks/Austin_Animal_Center_EDA.ipynb` (which resolves paths via `src/data_loader.py`) downloads Kaggle Version 1 automatically into `data/raw/` (or `AAC_DATA_DIR` if set) and verifies SHA-256 checksums for all three CSVs.
- **Manual:** Download [Kaggle Version 1 ZIP](https://www.kaggle.com/api/v1/datasets/download/aaronschlegel/austin-animal-center-shelter-intakes-and-outcomes?datasetVersionNumber=1) and extract `aac_intakes_outcomes.csv`, `aac_intakes.csv`, and `aac_outcomes.csv` into `data/raw/` (or set `AAC_DATA_DIR` to an existing directory).

### Step 3 — Run the Notebook
1. Launch JupyterLab from the **repository root** (`jupyter lab`), so `notebooks/Austin_Animal_Center_EDA.ipynb` resolves `src/` and `data/raw/` cleanly.
2. Open `notebooks/Austin_Animal_Center_EDA.ipynb` and choose **Kernel -> Restart Kernel and Run All Cells** to reproduce all data audits (§1), numerical/categorical EDA (§§2–3), analytical questions (§4.1–§4.8), and conclusions.

### Step 4 — Launch the Interactive §4.6 ML Web Demo (`ml_web_app/`)
```powershell
cd ml_web_app
.\run_app.ps1
```
Then open **http://127.0.0.1:8000** in your browser (if `fastapi`/`uvicorn` are not yet installed via `environment.yml`, install `pip install -r ml_web_app/requirements.txt`).
