"""
src/ingestion/loader.py
-----------------------
MCA Debt Settlement Lead Ingestion Pipeline.

Stages:
  1. Load raw CSV
  2. Validate required columns
  3. Parse dates + coerce types
  4. Deduplicate (business_name + contact_email)
  5. Apply hard-disqualify rules (too small, not behind)
  6. Persist: processed CSV + SQLite (raw_leads, disqualified_leads)
"""

from __future__ import annotations

import sqlite3

import pandas as pd

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)


def split_by_eligibility(df: pd.DataFrame, rules: dict):
    """Return eligible rows and the failed checks for each excluded input index."""
    fields = ["total_mca_balance", "monthly_gross_revenue", "months_delinquent"]
    values = df.reindex(columns=fields).apply(pd.to_numeric, errors="coerce")
    values = values.replace([float("inf"), float("-inf")], float("nan"))
    passed = pd.DataFrame(
        {
            "total_mca_balance": values.total_mca_balance
            >= rules["min_total_mca_balance"],
            "monthly_gross_revenue": values.monthly_gross_revenue
            >= rules["min_monthly_revenue"],
            "months_delinquent": values.months_delinquent
            > rules["max_months_delinquent"],
        }
    ).fillna(False)
    keep = passed.all(axis=1)
    eligible = df.loc[keep].copy()
    # A malformed CSV cell can make the entire source column text.
    eligible[fields] = values.loc[keep]
    return eligible, ~passed.loc[~keep]


class DebtSettlementIngestionPipeline:
    """
    Ingests raw MCA debt settlement leads, applies qualification gates,
    and persists snapshots for auditability.

    Usage:
        pipeline = DebtSettlementIngestionPipeline(config)
        df = pipeline.run()
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config

    def run(self) -> pd.DataFrame:
        logger.info("=== Debt Settlement Ingestion: START ===")
        df = self._load()
        df = self._validate_schema(df)
        df = self._parse_dates(df)
        df = self._coerce_types(df)
        df = self._deduplicate(df)
        df, n_disq = self._hard_disqualify(df)
        self._persist_processed(df)
        self._persist_sqlite(df)
        logger.info(
            f"=== Ingestion COMPLETE — {len(df):,} qualified leads "
            f"({n_disq:,} hard-disqualified) ==="
        )
        return df

    # ── Private ─────────────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        path = self.cfg.raw_data_path
        if not path.exists():
            raise FileNotFoundError(
                f"Raw data not found at {path}.\n"
                "Run: python data/raw/generate_leads.py"
            )
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} cols")
        return df

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.cfg.ingestion["required_columns"]) - set(df.columns)
        if missing:
            raise ValueError(f"Required columns missing: {missing}")
        logger.info("Schema validation passed")
        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.cfg.ingestion.get("date_columns", []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def _coerce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            "total_mca_balance",
            "monthly_gross_revenue",
            "total_daily_ach_debit",
            "monthly_debt_service",
            "payment_to_revenue_ratio",
            "debt_to_revenue_ratio",
            "avg_daily_balance",
            "nsf_count_90d",
            "ach_reversals_90d",
            "bank_account_frozen",
            "months_delinquent",
            "in_default",
            "has_active_lawsuit",
            "has_judgment",
            "has_bank_levy_threatened",
            "has_personal_guarantee",
            "confessions_of_judgment",
            "has_ucc_lien",
            "owner_fico",
            "n_mca_positions",
            "time_in_business_months",
            "called_in",
            "completed_consultation",
            "provided_bank_statements",
            "urgency_score",
            "days_since_inquiry",
            "enrolled",
            "est_settlement_savings_pct",
            "est_settlement_amount",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip().replace("nan", None)
        return df

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        subset = self.cfg.ingestion.get("dedup_subset")
        df = df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)
        logger.info(f"Deduplication: removed {before - len(df):,} duplicates")
        return df

    def _hard_disqualify(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Remove leads that cannot be served:
          - Total MCA balance too small to settle
          - Monthly revenue too low to structure any plan
          - Not yet delinquent (no urgency / motivation)

        Disqualified leads are stored separately for reporting.
        """
        rules = self.cfg.ingestion["hard_disqualify"]
        eligible, failed = split_by_eligibility(df, rules)
        disq_df = df.loc[failed.index].copy()
        disq_df["disqualify_reason"] = "hard_disqualify_at_ingestion"
        self._persist_disqualified(disq_df)

        df = eligible.reset_index(drop=True)
        n_disq = len(failed)
        logger.info(
            f"Hard-disqualify: removed {n_disq:,} leads "
            f"(balance < ${rules['min_total_mca_balance']:,}, "
            f"revenue < ${rules['min_monthly_revenue']:,}, or not delinquent)"
        )
        return df, n_disq

    def _persist_processed(self, df: pd.DataFrame) -> None:
        out = self.cfg.processed_data_path
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info(f"Processed CSV → {out}")

    def _persist_sqlite(self, df: pd.DataFrame) -> None:
        db = self.cfg.db_path
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db)
        try:
            df.to_sql("raw_leads", conn, if_exists="replace", index=False)
            logger.info(f"SQLite raw_leads → {db}")
        finally:
            conn.close()

    def _persist_disqualified(self, df: pd.DataFrame) -> None:
        db = self.cfg.db_path
        db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db)
        try:
            df.to_sql("disqualified_leads", conn, if_exists="replace", index=False)
            logger.info(f"SQLite disqualified_leads ({len(df):,} rows) → {db}")
        finally:
            conn.close()
