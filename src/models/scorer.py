"""
src/models/scorer.py
--------------------
Applies trained pipeline → enroll_probability + score_tier (hot/warm/cold).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)


class DebtSettlementScorer:

    def __init__(self, config: PipelineConfig, model_pipeline: Pipeline):
        self.cfg = config
        self.pipeline = model_pipeline

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Scoring {len(df):,} debt settlement leads...")
        drop = [c for c in self.cfg.features["drop_columns"] if c in df.columns]
        target = self.cfg.model["target_column"]
        X = df.drop(columns=drop + [target], errors="ignore")

        proba = self.pipeline.predict_proba(X)[:, 1]
        result = df.copy()
        result[self.cfg.scoring["score_column"]] = proba.round(4)
        result["score_tier"] = result[self.cfg.scoring["score_column"]].apply(
            self._tier
        )

        counts = result["score_tier"].value_counts().to_dict()
        logger.info(
            f"Tiers — 🔴 Hot: {counts.get('hot',0):,}  "
            f"🟡 Warm: {counts.get('warm',0):,}  "
            f"🔵 Cold: {counts.get('cold',0):,}"
        )
        return result

    def save_output(self, scored_df: pd.DataFrame) -> Path:
        out_cols = [
            c for c in self.cfg.scoring["output_columns"] if c in scored_df.columns
        ]
        for col in [
            "enroll_probability",
            "score_tier",
            "financial_distress_index",
            "legal_pressure_score",
            "bank_stress_score",
        ]:
            if col not in out_cols and col in scored_df.columns:
                out_cols.append(col)

        out_df = (
            scored_df[out_cols]
            .sort_values("enroll_probability", ascending=False)
            .reset_index(drop=True)
        )

        out_path = self.cfg.output_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        logger.info(f"Scored CSV → {out_path}")

        conn = sqlite3.connect(self.cfg.db_path)
        try:
            out_df.to_sql("scored_leads", conn, if_exists="replace", index=False)
            logger.info("SQLite scored_leads updated")
        finally:
            conn.close()

        return out_path

    def _tier(self, score: float) -> str:
        t = self.cfg.scoring["tier_thresholds"]
        if score >= t["hot"]:
            return "hot"
        if score >= t["warm"]:
            return "warm"
        return "cold"
