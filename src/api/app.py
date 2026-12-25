"""
src/api/app.py — MCA Debt Settlement Lead Scoring API

Endpoints:
  GET  /health              — Liveness
  GET  /model/info          — Model metadata + metrics
  POST /score               — Score batch of leads (JSON)
  POST /score/csv           — Score from CSV upload
  GET  /leads/top           — Top N scored leads from SQLite
  GET  /leads/stats         — Portfolio stats (tier mix, avg distress, etc.)
"""

from __future__ import annotations

import io
import json
import pickle
import sqlite3
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.features.engineer import DebtSettlementFeatureEngineer
from src.ingestion.loader import split_by_eligibility
from src.models.scorer import DebtSettlementScorer
from src.utils.config import PipelineConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)
cfg = PipelineConfig()

app = FastAPI(
    title=cfg.api.get("title", "MCA Debt Settlement Lead Scoring API"),
    version=cfg.api.get("version", "1.0.0"),
    description=(
        "Predicts enrollment probability for MCA debt settlement leads. "
        "Uses bank health, legal pressure, financial distress, and engagement signals "
        "to route leads to Hot / Warm / Cold tiers."
    ),
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def _load_model():
    p = cfg.model_artifact_path
    if not p.exists():
        raise RuntimeError(f"Model not found at {p}. Run training pipeline first.")
    with open(p, "rb") as f:
        return pickle.load(f)


try:
    _model = _load_model()
    _fe = DebtSettlementFeatureEngineer(cfg)
    _scorer = DebtSettlementScorer(cfg, _model)
    logger.info("API: model loaded")
except Exception as e:
    logger.warning(f"API: model not loaded — {e}")
    _model = _scorer = None


# ── Schemas ──────────────────────────────────────────────────────────────────


class LeadInput(BaseModel):
    lead_id: Optional[str] = Field(None, example="DS00001")
    business_name: Optional[str] = Field(None, example="Sunrise Diner LLC")
    industry: str = Field(..., example="Restaurant / Food Service")
    state: str = Field(..., example="FL")
    time_in_business_months: Optional[int] = Field(None, example=36)
    n_mca_positions: Optional[int] = Field(None, example=3)
    total_mca_balance: Optional[float] = Field(None, example=185000)
    total_daily_ach_debit: Optional[float] = Field(None, example=1800)
    monthly_gross_revenue: Optional[float] = Field(None, example=42000)
    monthly_debt_service: Optional[float] = Field(None, example=39600)
    payment_to_revenue_ratio: Optional[float] = Field(None, example=0.94)
    debt_to_revenue_ratio: Optional[float] = Field(None, example=4.4)
    avg_daily_balance: Optional[float] = Field(None, example=850)
    nsf_count_90d: Optional[int] = Field(None, example=7)
    ach_reversals_90d: Optional[int] = Field(None, example=4)
    bank_account_frozen: Optional[int] = Field(None, example=0)
    months_delinquent: Optional[int] = Field(None, example=3)
    in_default: Optional[int] = Field(None, example=1)
    has_active_lawsuit: Optional[int] = Field(None, example=1)
    has_judgment: Optional[int] = Field(None, example=0)
    has_bank_levy_threatened: Optional[int] = Field(None, example=1)
    has_personal_guarantee: Optional[int] = Field(None, example=1)
    confessions_of_judgment: Optional[int] = Field(None, example=2)
    has_ucc_lien: Optional[int] = Field(None, example=1)
    owner_fico: Optional[float] = Field(None, example=558)
    called_in: Optional[int] = Field(None, example=1)
    completed_consultation: Optional[int] = Field(None, example=1)
    provided_bank_statements: Optional[int] = Field(None, example=1)
    urgency_score: Optional[int] = Field(None, example=4)
    days_since_inquiry: Optional[int] = Field(None, example=1)
    lead_source: Optional[str] = Field(None, example="Google Ads (Search)")
    hardship_trigger: Optional[str] = Field(
        None, example="Over-leveraged (too many MCAs)"
    )
    prior_relief_attempt: Optional[str] = Field(None, example="None")
    primary_funder: Optional[str] = Field(None, example="Yellowstone Capital")
    est_settlement_savings_pct: Optional[float] = Field(None, example=0.42)
    est_settlement_amount: Optional[float] = Field(None, example=107000)
    enrolled: Optional[int] = Field(None, example=0)


class ScoredLead(BaseModel):
    lead_id: Optional[str]
    business_name: Optional[str]
    industry: str
    state: str
    total_mca_balance: Optional[float]
    monthly_gross_revenue: Optional[float]
    months_delinquent: Optional[float]
    urgency_score: Optional[float]
    enroll_probability: float
    score_tier: str
    financial_distress_index: Optional[float]
    legal_pressure_score: Optional[float]


class BatchScoreRequest(BaseModel):
    leads: list[LeadInput]


class DisqualifiedLead(BaseModel):
    row: int
    lead_id: Optional[str]
    failed_fields: list[str]


class BatchScoreResponse(BaseModel):
    scored: list[ScoredLead]
    count: int
    disqualified: list[DisqualifiedLead] = Field(default_factory=list)
    model_version: str = "1.0.0"


def _score_eligible(df: pd.DataFrame):
    """Filter before deriving features. Keep API requests out of the batch tables."""
    df = df.reset_index(drop=True)
    eligible, failed = split_by_eligibility(df, cfg.ingestion["hard_disqualify"])
    excluded = []
    for index, checks in failed.iterrows():
        lead_id = df.loc[index].get("lead_id")
        excluded.append(
            DisqualifiedLead(
                row=index + 1,
                lead_id=None if pd.isna(lead_id) else str(lead_id),
                failed_fields=checks.index[checks].tolist(),
            )
        )
    if eligible.empty:
        return pd.DataFrame(), excluded
    return _scorer.score(_fe.derive(eligible.reset_index(drop=True))), excluded


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health", tags=["System"])
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model/info", tags=["System"])
def model_info():
    if not _model:
        raise HTTPException(503, "Model not loaded")
    clf = _model.named_steps["classifier"]
    mp = cfg.output_path.parent / "metrics.json"
    metrics = json.loads(mp.read_text()) if mp.exists() else {}
    return {
        "model_type": type(clf).__name__,
        "n_estimators": getattr(clf, "n_estimators", None),
        "learning_rate": getattr(clf, "learning_rate", None),
        "max_depth": getattr(clf, "max_depth", None),
        "metrics": metrics,
    }


@app.post("/score", response_model=BatchScoreResponse, tags=["Scoring"])
def score_leads(request: BatchScoreRequest):
    """Score a batch of MCA debt settlement leads and return enrollment probability + tier."""
    if not _scorer:
        raise HTTPException(503, "Model not available. Run training pipeline first.")

    df = pd.DataFrame([lead.model_dump() for lead in request.leads])
    scored, excluded = _score_eligible(df)

    results = []
    for _, row in scored.iterrows():
        results.append(
            ScoredLead(
                lead_id=row.get("lead_id"),
                business_name=row.get("business_name"),
                industry=row.get("industry", ""),
                state=row.get("state", ""),
                total_mca_balance=row.get("total_mca_balance"),
                monthly_gross_revenue=row.get("monthly_gross_revenue"),
                months_delinquent=row.get("months_delinquent"),
                urgency_score=row.get("urgency_score"),
                enroll_probability=round(float(row["enroll_probability"]), 4),
                score_tier=row["score_tier"],
                financial_distress_index=row.get("financial_distress_index"),
                legal_pressure_score=row.get("legal_pressure_score"),
            )
        )
    return BatchScoreResponse(scored=results, count=len(results), disqualified=excluded)


@app.post("/score/csv", tags=["Scoring"])
async def score_csv(file: UploadFile = File(...)):
    if not _scorer:
        raise HTTPException(503, "Model not available.")
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"CSV parse error: {e}")
    scored, excluded = _score_eligible(df)
    columns = [
        "lead_id",
        "business_name",
        "industry",
        "state",
        "enroll_probability",
        "score_tier",
        "financial_distress_index",
        "legal_pressure_score",
    ]
    return {
        "count": len(scored),
        "scored": json.loads(scored.reindex(columns=columns).to_json(orient="records")),
        "disqualified": [item.model_dump() for item in excluded],
    }


@app.get("/leads/top", tags=["Data"])
def top_leads(
    n: int = Query(20, ge=1, le=500),
    tier: Optional[str] = Query(None, description="hot | warm | cold"),
):
    """Top N leads from the scored_leads table, sorted by enroll_probability."""
    db = cfg.db_path
    if not db.exists():
        raise HTTPException(404, "No data. Run pipeline first.")
    conn = sqlite3.connect(db)
    try:
        q, params = "SELECT * FROM scored_leads", []
        if tier:
            q += " WHERE score_tier = ?"
            params.append(tier)
        q += " ORDER BY enroll_probability DESC LIMIT ?"
        params.append(n)
        df = pd.read_sql_query(q, conn, params=params)
    finally:
        conn.close()
    return {"count": len(df), "leads": df.to_dict(orient="records")}


@app.get("/leads/stats", tags=["Data"])
def portfolio_stats():
    """Pipeline-level statistics across all scored leads."""
    db = cfg.db_path
    if not db.exists():
        raise HTTPException(404, "No data. Run pipeline first.")
    conn = sqlite3.connect(db)
    try:
        df = pd.read_sql("SELECT * FROM scored_leads", conn)
        disq = pd.read_sql("SELECT COUNT(*) as n FROM disqualified_leads", conn).iloc[
            0, 0
        ]
    except Exception:
        disq = 0
    finally:
        conn.close()

    return {
        "total_scored": len(df),
        "total_disqualified": int(disq),
        "tier_breakdown": df["score_tier"].value_counts().to_dict(),
        "avg_enroll_probability": round(float(df["enroll_probability"].mean()), 4),
        "avg_total_mca_balance": (
            round(float(df["total_mca_balance"].mean()), 0)
            if "total_mca_balance" in df.columns
            else None
        ),
        "avg_payment_to_revenue": (
            round(float(df["payment_to_revenue_ratio"].mean()), 4)
            if "payment_to_revenue_ratio" in df.columns
            else None
        ),
        "pct_with_active_lawsuit": (
            round(float(df["has_active_lawsuit"].mean()), 4)
            if "has_active_lawsuit" in df.columns
            else None
        ),
        "industry_mix": (
            df["industry"].value_counts().head(8).to_dict()
            if "industry" in df.columns
            else {}
        ),
        "lead_source_mix": (
            df["lead_source"].value_counts().to_dict()
            if "lead_source" in df.columns
            else {}
        ),
    }
