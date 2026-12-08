# Cesarean Delivery Risk Analysis and Causal Inference (DataSUS — Rio de Janeiro)

An end-to-end data science, predictive modeling, and causal inference pipeline investigating childbirth risk factors across Brazil's public healthcare system (SUS) in the state of Rio de Janeiro (2023). By integrating hospital procedure records (SIH-SUS) with live birth registries (SINASC), the project stratifies obstetric risk under the Robson Classification and applies a T-Learner framework to estimate the Conditional Average Treatment Effect (CATE) of cesarean versus vaginal delivery.

Developed during the 4th semester of undergraduate studies by Group 04 for the Data Science course (`ENG4040`, Class `33A`) at Pontifícia Universidade Católica do Rio de Janeiro (PUC-Rio).

> **Project Status (Archived Coursework):** This repository is archived as submitted at the end of the academic term and is no longer under active development. Due to semester time constraints, a few secondary items were left unfinished—most notably executing the final synthetic patient simulation in Section 10 and reconciling minor discrepancies between early notebook markdown notes and the final code execution outputs (the figures reported in this README reflect the actual final code outputs).

---

## Objectives

* Identify clinical, demographic, and institutional patterns associated with high-risk delivery procedures in the public hospital network.
* Stratify obstetric risk across the Robson Ten Group Classification System to distinguish baseline clinical risk from intervention-driven complications.
* Train, tune, and statistically validate classifiers for high-risk childbirth procedures using bootstrap confidence intervals and paired hypothesis testing.
* Quantify the heterogeneous causal effect (CATE) of cesarean delivery relative to vaginal delivery across maternal age, gestational age, and prior cesarean history.

---

## Data Sources and Record Linkage

All public health microdata were obtained from Brazil's Ministry of Health portal (**DataSUS**) for the state of Rio de Janeiro (2023), complemented by municipal boundaries from IBGE:

* **SIH-SUS (*Sistema de Informações Hospitalares*)**: 12 monthly `.dbc` files (`889,194` hospitalization records, `113` columns) filtered to childbirth procedure codes (`PROC_REA`), yielding `117,219` delivery hospitalizations across `21` selected columns.
* **SINASC (*Sistema de Informações sobre Nascidos Vivos*)**: Annual registry (`176,145` live birth records, `61` columns), filtered to `43` maternal, prenatal, Robson, and neonatal attributes.
* **Auxiliary Inputs**:
  * `2024_RJ_MUNICIPIOS.zip` — Municipal shapefiles (`RJ_Municipios_2024.shp`) for geospatial mapping.
  * `mapping_sih_sinasc.csv` — Variable dictionary and schema mapping for SIH-SUS and SINASC fields.

### Integration and Cleaning Pipeline

1. **Deterministic Record Linkage**: Inner join of SIH-SUS and SINASC on facility CNES (`ID_ESTABELECIMENTO`) and maternal date of birth (`DT_NASC_MAE`), subject to the temporal integrity constraint $\text{DT\_INTERNACAO} \le \text{DT\_NASC\_BEBE} \le \text{DT\_SAIDA\_SIH}$, producing `99,944` linked records (`66` columns).
2. **Data Hygiene**: Removal of 4 empty or constant fields (`NUM_PROC`, `INFEHOSP`, `COMPLEX`, `DIAG_SECUN`), recoding of DataSUS undefined placeholders (`99`) to `NaN`, and plausibility bounds on maternal age (`10–59`), paternal age (`13–80`), and birth weight (`400–6,000 g`).
3. **Domain Integrity Checks**: Invalidation of impossible obstetric histories (`QTDPARTNOR + QTDPARTCES > QTDGESTANT`), cross-validation of delivery mode (`PARTO`) against procedure codes (`PROC_REA`) (`98,105` consistent records), and deletion of missing values in core clinical columns (`IDADEMAE`, `PESO`, `QTDGESTANT`, `SEMAGESTAC`, `QTDPARTCES`).

The final analytical dataset contains **95,199 childbirth records** (`8,885` high-risk procedures [9.33%] and `86,314` standard-risk procedures [90.67%]) across **87 unique hospitals** and **90 of 92 Rio de Janeiro municipalities** (only Italva and Santa Maria Madalena had no resident records in the linked dataset).

---

## Notebook Structure

1. **Environment Setup**: Dependency installation (`readdbc`, `dbfread`, `plotly`, `kaleido`), workspace initialization, and archive ingestion.
2. **Variable Map**: Schema definitions and domain encodings for SIH-SUS and SINASC variables.
3. **Helper Functions**: Modular utilities for ZIP extraction, `.dbc`-to-`.csv` conversion, preprocessing pipelines, model comparison, randomized hyperparameter tuning, and bootstrap inference.
4. **Data Collection**: Automated extraction and unification of raw `.dbc` archives into CSV tables.
5. **Data Processing**: Childbirth procedure filtering and target engineering (`CESAREA_ALTO_RISCO`, `NORMAL_ALTO_RISCO`, `PARTO_ALTO_RISCO`, and `RISCO_ROBSON` grouping Robson 1–4 vs. 5–10).
6. **Data Integration**: Date standardization and constrained inner join between SIH-SUS and SINASC.
7. **Exploratory Data Analysis (EDA)**: Variable classification, integrity cleaning, descriptive statistics, univariate/bivariate distributions, correlation analysis, Robson stratification, hospital-level audit, temporal trend, and interactive choropleth mapping.
8. **Machine Learning**: Stratified 70/30 training across three modeling scenarios (General Model, T-Learner Vaginal, T-Learner Cesarean), comparing class weighting against SMOTE and tuning hyperparameters via `RandomizedSearchCV`.
9. **Statistical Validation and Causal Inference**: Paired bootstrap hypothesis testing, 95% bootstrap confidence intervals, confusion matrix and feature-importance diagnostics, and T-Learner CATE heterogeneity analysis.
10. **Patient Risk Simulation (Unexecuted Template)**: Counterfactual inference setup for a synthetic clinically low-risk patient profile (27-year-old nulliparous woman, singleton cephalic fetus at 38 weeks, 3,500 g, 10 prenatal visits, no congenital anomalies), drafted at the end of the term without saved execution output.

---

## Key Exploratory Findings

| Dimension | Category | High-Risk Rate | Notes |
| :--- | :--- | :---: | :--- |
| **Delivery Mode** | Vaginal (`n = 48,308`) | 6.96% | Baseline rate |
| **Delivery Mode** | Cesarean (`n = 46,891`) | 11.78% | ~1.69x relative risk vs. vaginal |
| **Admission Type** | Elective (`CAR_INT = 01`) | 2.20% | Scheduled admissions |
| **Admission Type** | Emergency (`CAR_INT = 02`) | 9.68% | ~4.4x relative risk vs. elective |
| **Gestation Multiplicity** | Singleton / Twins / Triplets+ | 9.03% / 23.13% / 33.33% | Sharp escalation with multiplicity |
| **Fetal Presentation** | Cephalic / Breech / Transverse | 9.01% / 20.42% / 26.19% | 47.49% cesarean rate even in cephalic presentation |
| **Congenital Anomaly** | Absent / Present | 9.46% / 21.65% | >2x risk when present |

* **Clinical Profile of High-Risk Deliveries**: High-risk cases presented longer hospital stays (mean `4.09` vs. `2.97` days), lower birth weights (`3,014.6 g` vs. `3,158.5 g`), earlier gestational age (`37.80` vs. `38.50` weeks), and slightly older maternal age (`27.25` vs. `26.27` years).
* **Robson Classification**: Complication rates peaked in Groups **09** (`26.2%`), **08** (`22.9%`), **06** (`20.9%`), **07** (`17.3%`), and **10** (`14.2%`). Within clinically low-risk mothers (Robson 1–4), intervention groups (**Group 02**: `12.7%` high-risk, `60.28%` cesarean; **Group 04**: `12.6%` high-risk, `46.89%` cesarean) experienced roughly double the high-risk rate of spontaneous-labor groups (**Group 01**: `6.4%` high-risk, `31.23%` cesarean; **Group 03**: `5.6%` high-risk, `13.42%` cesarean).
* **Institutional Concentration**: Among low-risk pregnancies (Robson 1–4) in the 74 facilities with more than 50 deliveries, high-risk rates varied drastically across hospitals, reaching `96.99%` at CNES `2708353` (IFF/FIOCRUZ, a tertiary referral center specializing in complex gestations), followed by CNES `2269945` (`56.91%`, `n = 2,235`) and CNES `2270021` (`55.92%`, `n = 692`).
* **Temporal Stability**: Monthly high-risk rates throughout 2023 showed minimal seasonal variation, remaining between approximately `8.6%` (November) and `9.9%` (February).
* **Prenatal Risk Subsetting**: Every high-risk delivery procedure (`100%`) occurred within the `GESTRISCO == 1` subset (`0.00%` when `GESTRISCO == 0`), allowing the modeling cohort to be scoped cleanly to `92,788` records.

---

## Predictive Modeling and Statistical Validation

Models were trained on `24` maternal, prenatal, neonatal, and institutional features using a `scikit-learn` / `imbalanced-learn` pipeline (median imputation and `StandardScaler` for numerical variables; most-frequent imputation and `OneHotEncoder` for categorical variables) with a stratified 70/30 split across three setups:

* **General Model (`PARTO_ALTO_RISCO`)**: `64,951` train / `27,837` test samples.
* **T-Learner Vaginal (`NORMAL_ALTO_RISCO`)**: `33,815` train / `14,493` test samples.
* **T-Learner Cesarean (`CESAREA_ALTO_RISCO`)**: `31,136` train / `13,344` test samples.

Including `ID_ESTABELECIMENTO` raised average ROC-AUC from approximately `0.74` to `0.97`, confirming that hospital-level protocols and referral profiles are major statistical drivers of procedure classification.

### Tuned T-Learner Test-Set Performance

Hyperparameters were optimized via 3-fold `RandomizedSearchCV` targeting ROC-AUC (`25` iterations for LightGBM and XGBoost; `15` for Logistic Regression), comparing cost-sensitive weighting (`Base`) against `SMOTE`:

| Scenario | Model | ROC-AUC | Recall (Class 1) | Precision (Class 1) |
| :--- | :--- | :---: | :---: | :---: |
| **T-Learner Cesarean** | `XGB_Base_Tuned` | 0.9919 | 0.9837 | 0.7689 |
| **T-Learner Cesarean** | `LGBM_SMOTE_Tuned` | 0.9918 | 0.9306 | 0.8268 |
| **T-Learner Cesarean** | `XGB_SMOTE_Tuned` | 0.9918 | 0.9288 | 0.8288 |
| **T-Learner Cesarean** | **`LGBM_Base_Tuned` (Selected)** | **0.9915** | **0.9831** | **0.7735** |
| **T-Learner Cesarean** | `LogReg_Base_Tuned` | 0.9909 | 0.9849 | 0.7566 |
| **T-Learner Cesarean** | `LogReg_SMOTE_Tuned` | 0.9908 | 0.9783 | 0.7690 |
| **T-Learner Vaginal** | `XGB_SMOTE_Tuned` | 0.9612 | 0.4727 | 0.6203 |
| **T-Learner Vaginal** | `XGB_Base_Tuned` | 0.9610 | 0.9683 | 0.3341 |
| **T-Learner Vaginal** | `LGBM_Base_Tuned` | 0.9606 | 0.9534 | 0.3462 |
| **T-Learner Vaginal** | `LGBM_SMOTE_Tuned` | 0.9604 | 0.5074 | 0.5940 |
| **T-Learner Vaginal** | **`LogReg_Base_Tuned` (Selected)** | **0.9593** | **0.9871** | **0.3124** |
| **T-Learner Vaginal** | `LogReg_SMOTE_Tuned` | 0.9591 | 0.9673 | 0.3248 |

### Model Selection, Bootstrap Validation, and Diagnostics

Paired bootstrap testing (`1,000` resamples) showed negligible practical AUC gaps (`<= 0.0019`) between top tuned models. Prioritizing parsimony, high sensitivity for clinical screening, and avoiding synthetic-data distortion from SMOTE, the final T-Learner pairs **`LGBM_Base_Tuned`** (cesarean arm) with **`LogReg_Base_Tuned`** (vaginal arm):

* **Cesarean Arm (`LGBM_Base_Tuned`)**:
  * **Bootstrap Mean ROC-AUC**: `0.9915` — 95% CI: `[0.9904, 0.9926]`.
  * **Classification Profile** (`n = 13,344`): Accuracy `0.96`, Class 1 Recall `0.98`, Precision `0.77`, F1-score `0.87`.
  * **Confusion Matrix**: `11,210` TN, `477` FP, `28` FN, `1,629` TP (very low false-negative rate).
  * **Primary Feature Drivers**: `ID_ESTABELECIMENTO` dominates, followed by biological clinical factors (`PESO`, `SEMAGESTAC`) and maternal education (`INSTRU`).
* **Vaginal Arm (`LogReg_Base_Tuned`)**:
  * **Bootstrap Mean ROC-AUC**: `0.9593` — 95% CI: `[0.9557, 0.9625]`.
  * **Classification Profile** (`n = 14,493`, support `13,484` negative vs. `1,009` positive): Accuracy `0.85`, Class 1 Recall `0.99`, Precision `0.31`, F1-score `0.47` — acting as a high-sensitivity screening model.
  * **Primary Feature Drivers**: `ID_ESTABELECIMENTO` leads by an order of magnitude (aggregated absolute coefficient `> 100`), followed by prenatal consultation count (`CONSPRENAT`, `~12`) and secondary socioeconomic/clinical variables (`ESCMAEAGR1`, `ESTCIVMAE`, `CONSULTAS`, `KOTELCHUCK`).

---

## Causal Inference: T-Learner CATE Analysis

Using the two selected outcome models, the individual treatment effect was estimated on the cesarean test cohort (`n = 13,344`) as:

$$\widehat{\text{CATE}}(x) = \hat{P}(\text{High Risk} \mid X = x, T = \text{Cesarean}) - \hat{P}(\text{High Risk} \mid X = x, T = \text{Vaginal})$$

* **Average Treatment Effect (ATE)**: **`+0.0193`** (**+1.93 percentage points**). On average across the evaluated cohort, cesarean delivery is associated with a 1.93 percentage-point increase in the probability of a high-risk delivery procedure compared to vaginal delivery, with the CATE distribution centered tightly near zero and exhibiting a heavier positive right tail.
* **Prior Cesarean History**: Patients with `0` or `1` prior cesareans show a positive median CATE, indicating elevated risk from surgical delivery. For patients with `2` or `3+` prior cesareans, the median shifts slightly below zero, reflecting that the relative risk penalty of cesarean delivery disappears when compared against the elevated clinical risks of vaginal birth after multiple cesareans (VBAC).
* **Gestational Age**: Preterm deliveries (`<37` weeks) display the widest CATE dispersion (whiskers spanning approximately `-0.034` to `+0.036`, median near zero), capturing both emergency scenarios where cesarean delivery is protective (negative CATE) and high-risk interventions. Full-term (`39–41` weeks) and post-term (`42+` weeks) deliveries show narrower, predominantly positive CATE distributions.
* **Maternal Age**: Adolescents (`<20`) and adult mothers (`20–34`) exhibit consistently positive medians with moderate variance, whereas advanced maternal age cohorts (`35–40` and `40+`) display substantially wider variance (whiskers from approximately `-0.026` to `+0.021` in `40+`) and medians shifting near or slightly below zero.

---

## Tech Stack

* **Language and Environment**: Python 3.12, Jupyter Notebook / Google Colab
* **DataSUS Ingestion**: `readdbc`, `dbfread`, `simpledbf`
* **Data Processing and Statistics**: `pandas`, `numpy`, `scipy`
* **Visualization and Geospatial**: `matplotlib`, `seaborn`, `plotly`, `kaleido`, `geopandas`
* **Machine Learning**: `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`

---

## Getting Started

### Prerequisites

Install the packages not bundled by default in standard Python / Colab environments:

```bash
pip install readdbc dbfread plotly kaleido
plotly_get_chrome
```

Standard scientific and ML dependencies (`pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `geopandas`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`) are pre-installed in Google Colab or can be installed via `pip`.

### Required Data Archives

Raw DataSUS files are excluded from version control due to file size. Download the 2023 Rio de Janeiro archives from DataSUS (SIH-SUS and SINASC) and IBGE municipal shapefiles, and supply the following four files when prompted in Section 1.5:

* `2023-RJ-SIH.zip`
* `2023-RJ-SINASC.zip`
* `2024_RJ_MUNICIPIOS.zip`
* `mapping_sih_sinasc.csv`

### Execution

1. Open `ENG4040-Grupo04-33A.ipynb` in Google Colab (recommended) or a local Jupyter instance.
2. Execute Section 1 to install dependencies, initialize the `data/` directory hierarchy, and upload the four input files.
3. Run Sections 2 through 9 sequentially to reproduce ingestion, record linkage, EDA visualizations, model tuning, bootstrap validation, and CATE plots.

---

## Methodological Notes and Known Limitations

* **Scope and Completeness**: As a 4th-semester coursework deliverable developed under strict term deadlines, the notebook prioritizes exploratory breadth and a full predictive/causal workflow over production engineering or exhaustive clinical auditing.
* **Observational Causal Assumptions**: T-Learner CATE estimates rely on conditional exchangeability (no unmeasured confounders) and overlap; administrative DataSUS tables do not capture detailed clinical chart variables (e.g., fetal distress tracings, maternal comorbidities beyond ICD-10 admission codes).
* **Institutional Confounding**: The dominant predictive weight of `ID_ESTABELECIMENTO` reflects both hospital-specific clinical culture and tertiary referral selection (e.g., complex cases routed to specialized centers such as IFF/FIOCRUZ).
* **Section 10 Reference Note**: Section 10 was left unexecuted upon submission. If re-running the notebook through Section 10, bind `best_model_cesarea = tuned_cesarea_models["LGBM_Base_Tuned"]` and `best_model_normal = tuned_normal_models["LogReg_Base_Tuned"]` (along with their string identifiers) beforehand so Cells 173 and 175 resolve the trained pipelines from Section 9.
