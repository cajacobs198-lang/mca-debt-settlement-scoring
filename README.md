# 💼 MCA Debt Settlement Lead Scoring Engine

> **Synthetic demonstration of enrollment prediction for MCA debt settlement leads.**
> The example separates two decisions. Which fictional records meet the intake rules? Of those, which receive the highest estimated enrollment probability?

## One eligibility check for three entry points

A row with a $9,999 balance fails the demo’s $10,000 minimum. It should get the same result whether it arrives in a nightly import, a JSON request or a CSV upload. All three paths use [the same check](src/ingestion/loader.py) before deriving features. The [regression tests](tests/test_all.py) run the same synthetic examples through all three paths.

The thresholds are illustrative. The model learns from generated examples and has no validation on actual enrollment outcomes.

---

## 🏗️ Architecture

```
Raw CSV  (web form / affiliate feed / CRM export)
         │
         ▼
┌────────────────────────┐
│   Ingestion Layer      │  Schema validation → dedup → hard-disqualify gate
│                        │  SQLite: raw_leads + disqualified_leads tables
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│   Feature Engineer     │  10 MCA-domain features:
│                        │  bank_stress_score, legal_pressure_score,
│                        │  financial_distress_index, engagement_score,
│                        │  debt_relief_savings_opportunity, + 5 more
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│   ML Training          │  GradientBoostingClassifier
│   Pipeline             │  ColumnTransformer: median impute + scale (num)
│                        │  + OHE (cat) + RandomizedSearchCV (AUC-optimized)
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│   Scoring Engine       │  enroll_probability [0–1]
│                        │  Tier: HOT / WARM / COLD
└───────────┬────────────┘
            │
       ┌────┴────┐
       ▼         ▼
    CSV out    SQLite (3 tables)
                    │
             FastAPI REST API
     POST /score  │  GET /leads/top  │  GET /leads/stats
```

---

## Model performance on a synthetic holdout

**ROC-AUC 0.9728 on 415 generated examples.** The [generator](data/raw/generate_leads.py) assigns `enrolled = 1` when a noisy score combining financial distress and behavior exceeds 0.45. The model sees many of the inputs used to construct the target. These results measure how well it recovers that rule. Real outcomes require separate validation.

Reproduce the run from the repository root after installing the requirements. The data seed is 42 and the stratified 80/20 split uses seed 42. The example used Python 3.12 and scikit-learn 1.4.

```bash
python data/raw/generate_leads.py
python main.py --full
python -m json.tool data/output/metrics.json
```

| Synthetic holdout metric | Result |
| --- | ---: |
| ROC-AUC | 0.9728 |
| F1 | 0.9244 |
| Precision | 0.8796 |
| Recall | 0.9741 |
| Accuracy | 0.8964 |

At a cutoff of 0.40, the confusion matrix contains 263 true positives, 36 false positives, 109 true negatives and 7 false negatives. The operational tier boundaries are configured separately.

---

## 🧠 MCA Debt Settlement Features Engineered

| Feature | Description | Signal |
|---|---|---|
| `financial_distress_index` | Holistic distress [0-1]: payment ratio + delinquency + bank + legal + stack depth | Single strongest composite — tells the full story |
| `bank_stress_score` | Composite [0-1]: NSF count, ACH reversals, low balance, frozen account | Bank health = ability to sustain any repayment plan |
| `legal_pressure_score` | Composite [0-1]: active lawsuit, judgment, levy threat, COJ count, UCC lien | Legal pressure = enrollment urgency |
| `engagement_score` | Composite [0-1]: called in, completed consult, provided docs, recency | Intent signal — what has the merchant actually done? |
| `debt_relief_savings_opportunity` | Normalized savings potential [0-1]: balance size × delinquency × stack depth | More leverage = more savings = more reason to enroll |
| `daily_debit_to_revenue_ratio` | Daily ACH debits ÷ avg daily revenue | > 1.0 = merchant is underwater every single day |
| `payment_stress_tier` | PTR bucketed: low / moderate / elevated / high / critical / insolvent | Non-linear — lenders want category, not just number |
| `delinquency_tier` | Months behind: current / 30 days / 90 days / 6mo / 12mo / 12mo+ | Threshold effects matter — 90 days is a step change |
| `balance_tier` | Total MCA balance bucket: micro → enterprise | Sets settlement case size and fee context |
| `positions_per_year_in_business` | MCA stack count ÷ years in business | Stacking velocity — chronic re-borrower vs. one-time |

---

## Eligibility rules for the demo

| Field | Required value |
| --- | --- |
| `total_mca_balance` | At least $10,000 |
| `monthly_gross_revenue` | At least $8,000 |
| `months_delinquent` | Greater than 0 |

Missing or nonfinite gate values fail the corresponding check. The batch import still validates required columns and stores excluded records in SQLite. Neither API route writes to the batch tables.

For both `POST /score` and `POST /score/csv`, `count` is the number scored. Each entry in `disqualified` includes a one-based data row number, the lead ID if supplied, and every gate field that failed. Excluded records receive no prediction or tier. When all rows fail, the response looks like this.

```json
{
  "count": 0,
  "scored": [],
  "disqualified": [
    {"row": 1, "lead_id": "DS00001", "failed_fields": ["total_mca_balance"]}
  ]
}
```

The JSON endpoint also returns `model_version`. Both endpoints require a loaded model. For CSV, send the generated input as multipart form field `file`.

---

## 📁 Project Structure

```
mca-debt-settlement-scoring/
├── main.py                              # Pipeline orchestrator (CLI)
├── requirements.txt
├── pytest.ini
├── Makefile
├── Dockerfile
│
├── configs/
│   └── pipeline.yaml                    # All config: paths, thresholds, features, model params
│
├── data/
│   ├── raw/
│   │   ├── generate_leads.py            # Synthetic data generator (3,000 merchants)
│   │   └── leads.csv                    # Generated input (git-ignored)
│   ├── processed/
│   │   └── leads_cleaned.csv            # Post-ingestion, hard-disqualify filtered
│   └── output/
│       ├── leads_scored.csv             # Scored + tiered output, sorted by probability
│       ├── model.pkl                    # Serialized sklearn Pipeline
│       ├── metrics.json                 # Evaluation metrics
│       └── leads.db                     # SQLite: raw_leads, disqualified_leads, scored_leads
│
├── src/
│   ├── ingestion/
│   │   └── loader.py                    # DebtSettlementIngestionPipeline
│   ├── features/
│   │   └── engineer.py                  # DebtSettlementFeatureEngineer (10 features)
│   ├── models/
│   │   ├── trainer.py                   # DebtSettlementTrainer (train, eval, save)
│   │   └── scorer.py                    # DebtSettlementScorer (inference, tiers)
│   ├── api/
│   │   └── app.py                       # FastAPI (POST /score, GET /leads/top, /leads/stats)
│   └── utils/
│       ├── config.py                    # PipelineConfig (typed YAML wrapper)
│       └── logger.py                    # Structured logging → stdout + file
│
├── tests/
│   └── test_all.py                      # Ingestion, features, model, scorer and API tests
│
└── logs/
    └── pipeline_YYYYMMDD.log
```

---

## ⚡ Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/cajacobs198-lang/mca-debt-settlement-scoring.git
cd mca-debt-settlement-scoring
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate sample data

```bash
python data/raw/generate_leads.py
```

The raw file includes duplicates. In this run, 1,686 of 3,075 rows (54.8%) had `enrolled = 1` before cleaning.

### 3. Train and score

```bash
python main.py --full
```

Compare `data/output/metrics.json` with the [synthetic holdout](#model-performance-on-a-synthetic-holdout) above. The scored CSV includes training records, so use the holdout for evaluation.

### 4. Other Modes

```bash
python main.py --train    # Train only
python main.py --score    # Score only
python main.py --api      # Start FastAPI at http://localhost:8000
```

### 5. Score a Lead via API

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "leads": [{
      "lead_id": "DS99001",
      "business_name": "Sunrise Diner LLC",
      "industry": "Restaurant / Food Service",
      "state": "FL",
      "n_mca_positions": 3,
      "total_mca_balance": 185000,
      "total_daily_ach_debit": 2100,
      "monthly_gross_revenue": 42000,
      "payment_to_revenue_ratio": 1.10,
      "debt_to_revenue_ratio": 4.4,
      "avg_daily_balance": 650,
      "nsf_count_90d": 8,
      "ach_reversals_90d": 5,
      "bank_account_frozen": 0,
      "months_delinquent": 4,
      "in_default": 1,
      "has_active_lawsuit": 1,
      "has_judgment": 0,
      "has_bank_levy_threatened": 1,
      "has_personal_guarantee": 1,
      "confessions_of_judgment": 2,
      "has_ucc_lien": 1,
      "owner_fico": 548,
      "called_in": 1,
      "completed_consultation": 1,
      "provided_bank_statements": 1,
      "urgency_score": 4,
      "days_since_inquiry": 1
    }]
  }'
```

**Illustrative response**

```json
{
  "scored": [{
    "lead_id": "DS99001",
    "business_name": "Sunrise Diner LLC",
    "industry": "Restaurant / Food Service",
    "state": "FL",
    "total_mca_balance": 185000,
    "monthly_gross_revenue": 42000,
    "months_delinquent": 4,
    "urgency_score": 4,
    "enroll_probability": 0.9873,
    "score_tier": "hot",
    "financial_distress_index": 0.8241,
    "legal_pressure_score": 0.7850
  }],
  "count": 1,
  "disqualified": [],
  "model_version": "1.0.0"
}
```

### 6. Portfolio Stats

```bash
curl http://localhost:8000/leads/stats
```

This endpoint summarizes the current scored data, including training rows.

### 7. Run Tests

```bash
pytest
pytest -k test_api   # Run just the JSON and CSV eligibility examples
```

---

## 🔧 Key Configuration (`configs/pipeline.yaml`)

```yaml
ingestion:
  hard_disqualify:
    min_total_mca_balance:  10000   # below = nothing to settle
    min_monthly_revenue:     8000   # below = can't structure a plan
    max_months_delinquent:      0   # must be behind on something

scoring:
  tier_thresholds:
    hot:  0.65    # Call today — distressed, engaged, qualifies
    warm: 0.40    # Follow up — needs nurturing or more docs
    cold: 0.0     # Do not pursue
```

All thresholds, feature definitions, bin ranges, and model hyperparameter grids
are centralized in `configs/pipeline.yaml` — no hardcoded values anywhere in logic.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Data | Pandas 2.x, NumPy |
| ML | Scikit-learn (GBM, RandomizedSearchCV, ColumnTransformer) |
| API | FastAPI + Uvicorn |
| Storage | SQLite — 3 tables: raw_leads, disqualified_leads, scored_leads |
| Config | YAML (PyYAML) |
| Testing | pytest + pytest-cov |

---

## 📤 Illustrative Output (`leads_scored.csv`)

| lead_id | business_name | industry | total_mca_balance | payment_to_revenue | months_delinquent | urgency_score | enroll_probability | score_tier |
|---|---|---|---|---|---|---|---|---|
| DS00892 | Business #892 | Auto Repair | $186,000 | 1.197 | 6 | 4 | 0.9975 | **hot** |
| DS00214 | Business #214 | Restaurant | $133,700 | 0.516 | 4 | 3 | 0.9844 | **hot** |
| DS00517 | Business #517 | Retail | $71,000 | 0.412 | 2 | 1 | 0.4823 | **warm** |
| DS00033 | Business #33 | Staffing | $169,100 | 1.071 | 1 | 1 | 0.1882 | cold |

---

## 📈 Roadmap

- [ ] SHAP per-lead explainability ("why is this lead hot?")
- [ ] Webhook intake endpoint for real-time lead scoring
- [ ] Streamlit intake dashboard for consultants
- [ ] Automated re-scoring on 30-day follow-up cycle
- [ ] Lender match layer — match qualified leads to best funder profile
- [ ] Docker + Vultr one-command deployment
