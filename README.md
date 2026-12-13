# SARPS – Student Academic Risk Prediction System

Prototype for *An Optimized Random Forest-Based Approach for Predicting Student Academic Risk Through Feature Selection and Hyperparameter Tuning* (MSCS 213 – Computational Science, Batangas State University – The National Engineering University, Alangilan Campus).

Data: UCI "Student Performance" (Cortez & Silva, 2008), Portuguese-language course, 649 records. Label: `at risk` = final grade G3 < 10 (0–20 scale).

## Layout
```
app.py                  Streamlit application (5 modules)
src/sarps_lib.py        preprocessing, feature selector, pipeline (shared by training and app)
src/train.py            experiments (baseline vs optimized RF, nested CV, importance)
src/eda.py, figures.py  exploratory statistics and static figures
model/                  trained pipelines (joblib) + metadata
results/                results_*.json (all reported numbers), figures, screenshots
data/                   UCI CSV files and attribute description
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the experiments
```bash
cd src
python train.py data/student-por.csv main --save-model        # main experiment (~10 min on 2 cores)
python train.py data/student-por.csv por_noG --drop G1,G2     # ablation: no previous-period grades
python train.py data/student-mat.csv mat                      # replication on the Mathematics course
python eda.py && python figures.py
```
All randomness uses seed 42. scikit-learn 1.9.1 was used; the pickled pipeline requires the same major version (pinned in `requirements.txt`).

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository (include `model/`, `results/results_main.json`, `data/`, `assets/`, `.streamlit/`).
2. At share.streamlit.io choose the repository, branch and `app.py` as the entry point, then deploy.
(Vercel is not recommended: Streamlit needs a persistent WebSocket server.)

## Ethics
Records use synthetic identifiers; no names or contact data are present. SARPS is a decision-support prototype: predictions are statistical estimates and require human review before any academic intervention.
