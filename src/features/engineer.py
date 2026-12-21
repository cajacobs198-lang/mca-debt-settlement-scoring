"""
src/features/engineer.py
------------------------
Feature engineering for MCA Debt Settlement lead scoring.

Domain-driven engineered features:
  balance_tier              — Total MCA balance bucket (settlement sizing)
  payment_stress_tier       — Payment-to-revenue stress category
  delinquency_tier          — Delinquency severity bucket
  daily_debit_to_revenue    — Daily ACH drain as % of daily revenue
  positions_per_year        — MCA stacking velocity (aggressiveness)
  debt_relief_savings_opp   — Estimated $ savings from settlement [0-1 normalized]
  bank_stress_score         — Composite bank distress [0-1]
  legal_pressure_score      — Composite legal/enforcement pressure [0-1]
  engagement_score          — Lead behavior / intent composite [0-1]
  financial_distress_index  — Holistic distress signal combining all dimensions [0-1]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger
from src.utils.config import PipelineConfig

logger = get_logger(__name__)


class DebtSettlementFeatureEngineer:

    def __init__(self, config: PipelineConfig):
        self.cfg = config

    def derive(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Feature Engineering: deriving debt settlement features...")
        df = df.copy()
        df = self._balance_tier(df)
        df = self._payment_stress_tier(df)
        df = self._delinquency_tier(df)
        df = self._daily_debit_to_revenue(df)
        df = self._positions_per_year(df)
        df = self._debt_relief_savings_opportunity(df)
        df = self._bank_stress_score(df)
        df = self._legal_pressure_score(df)
        df = self._engagement_score(df)
        df = self._financial_distress_index(df)
        logger.info("Feature Engineering: 10 derived features added")
        return df

    def get_X_y(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        target = self.cfg.model["target_column"]
        drop_cols = [c for c in self.cfg.features["drop_columns"] if c in df.columns]
        X = df.drop(columns=drop_cols + [target], errors="ignore")
        y = df[target].astype(int)
        logger.info(f"Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
        return X, y

    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        num_cols = [c for c in self.cfg.features["numeric_columns"] if c in X.columns]
        cat_cols = [
            c for c in self.cfg.features["categorical_columns"] if c in X.columns
        ]
        accounted = set(num_cols + cat_cols)
        extra_num = [
            c
            for c in X.columns
            if c not in accounted and pd.api.types.is_numeric_dtype(X[c])
        ]
        num_cols += extra_num
        logger.info(
            f"Preprocessor: {len(num_cols)} numeric, {len(cat_cols)} categorical"
        )
        return ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    num_cols,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            (
                                "ohe",
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=False
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                ),
            ],
            remainder="drop",
        )

    # ── Derived features ─────────────────────────────────────────────────────

    def _balance_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        df["balance_tier"] = pd.cut(
            df["total_mca_balance"],
            bins=self.cfg.features["balance_bins"],
            labels=self.cfg.features["balance_labels"],
            right=False,
        ).astype(str)
        df.loc[df["total_mca_balance"].isna(), "balance_tier"] = "unknown"
        return df

    def _payment_stress_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Bucket payment-to-revenue ratio into stress tiers.
        > 0.50 means more than half of revenue goes to MCA payments — extreme stress.
        """
        df["payment_stress_tier"] = pd.cut(
            df["payment_to_revenue_ratio"],
            bins=self.cfg.features["ptr_bins"],
            labels=self.cfg.features["ptr_labels"],
            right=False,
        ).astype(str)
        df.loc[df["payment_to_revenue_ratio"].isna(), "payment_stress_tier"] = "unknown"
        return df

    def _delinquency_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Bucket months delinquent into settlement-relevant tiers.
        Key inflection points: 30 days (1mo), 90 days (3mo), 6mo, 12mo+
        """

        def tier(m):
            if pd.isna(m):
                return "unknown"
            m = int(m)
            if m == 0:
                return "current"
            if m <= 1:
                return "30_days"
            if m <= 3:
                return "90_days"
            if m <= 6:
                return "6_months"
            if m <= 12:
                return "12_months"
            return "over_12_months"

        df["delinquency_tier"] = df["months_delinquent"].apply(tier)
        return df

    def _daily_debit_to_revenue(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Daily ACH debit as a fraction of average daily revenue.
        > 1.0 means debits exceed daily revenue — merchant is underwater daily.
        """
        daily_rev = df["monthly_gross_revenue"].fillna(0) / 22  # business days
        df["daily_debit_to_revenue_ratio"] = (
            (df["total_daily_ach_debit"].fillna(0) / daily_rev.replace(0, np.nan))
            .clip(0, 5)
            .round(4)
        )
        return df

    def _positions_per_year(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MCA stacking velocity: number of positions per year in business.
        High velocity = merchant has been repeatedly re-leveraging.
        """
        tib_years = (df["time_in_business_months"].fillna(12) / 12).clip(lower=0.5)
        df["positions_per_year_in_business"] = (
            (df["n_mca_positions"].fillna(1) / tib_years).clip(0, 10).round(3)
        )
        return df

    def _debt_relief_savings_opportunity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalized savings opportunity [0-1].
        Combines balance size with estimated settlement discount potential.
        More delinquency + more positions = more leverage to negotiate.
        """
        balance_score = np.clip(df["total_mca_balance"].fillna(0) / 200_000, 0, 1)
        delinq_score = np.clip(df["months_delinquent"].fillna(0) / 12, 0, 1)
        stack_score = np.clip((df["n_mca_positions"].fillna(1) - 1) / 4, 0, 1)
        df["debt_relief_savings_opportunity"] = (
            0.40 * balance_score + 0.35 * delinq_score + 0.25 * stack_score
        ).round(4)
        return df

    def _bank_stress_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite bank account distress score [0-1]. Higher = more distressed.

        Factors:
          - NSF count (0-30 in 90 days)
          - ACH reversals (funders bouncing debits)
          - Low / negative avg daily balance
          - Frozen account flag
        """
        nsf_score = np.clip(df["nsf_count_90d"].fillna(0) / 15, 0, 1)
        reversal_score = np.clip(df["ach_reversals_90d"].fillna(0) / 10, 0, 1)
        balance_score = 1 - np.clip(df["avg_daily_balance"].fillna(0) / 10_000, 0, 1)
        frozen_score = df["bank_account_frozen"].fillna(0)

        df["bank_stress_score"] = (
            0.30 * nsf_score
            + 0.25 * reversal_score
            + 0.25 * balance_score
            + 0.20 * frozen_score
        ).round(4)
        return df

    def _legal_pressure_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Composite legal / enforcement pressure score [0-1]. Higher = more pressure.

        Factors:
          - Active lawsuit (funder has sued)
          - Judgment obtained (lost in court)
          - Bank levy threatened
          - Confessions of judgment signed
          - UCC lien on assets
          - Personal guarantee exposure
        """
        df["legal_pressure_score"] = (
            (
                0.25 * df["has_active_lawsuit"].fillna(0)
                + 0.25 * df["has_judgment"].fillna(0)
                + 0.20 * df["has_bank_levy_threatened"].fillna(0)
                + 0.15 * np.clip(df["confessions_of_judgment"].fillna(0) / 2, 0, 1)
                + 0.10 * df["has_ucc_lien"].fillna(0)
                + 0.05 * df["has_personal_guarantee"].fillna(0)
            )
            .clip(0, 1)
            .round(4)
        )
        return df

    def _engagement_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Lead behavioral engagement [0-1].
        Called in + completed consultation + provided docs = serious intent.
        Recency boost for fresh inquiries.
        """
        recency = 1 - np.clip(df["days_since_inquiry"].fillna(30) / 45, 0, 1)
        df["engagement_score"] = (
            0.30 * df["completed_consultation"].fillna(0)
            + 0.25 * df["provided_bank_statements"].fillna(0)
            + 0.25 * df["called_in"].fillna(0)
            + 0.20 * recency
        ).round(4)
        return df

    def _financial_distress_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Holistic financial distress index [0-1].
        Combines all major dimensions — useful for human reviewers
        without needing to interpret the ML score.

        High FDI + high engagement = ideal enrollment candidate.
        """
        ptr_score = np.clip(df["payment_to_revenue_ratio"].fillna(0) / 1.0, 0, 1)
        delinq_score = np.clip(df["months_delinquent"].fillna(0) / 12, 0, 1)
        bank_stress = df.get(
            "bank_stress_score", pd.Series(0.5, index=df.index)
        ).fillna(0.5)
        legal_press = df.get(
            "legal_pressure_score", pd.Series(0, index=df.index)
        ).fillna(0)
        stack_score = np.clip((df["n_mca_positions"].fillna(1) - 1) / 4, 0, 1)
        fico_score = 1 - np.clip((df["owner_fico"].fillna(600) - 400) / 400, 0, 1)

        df["financial_distress_index"] = (
            (
                0.25 * ptr_score
                + 0.20 * delinq_score
                + 0.18 * bank_stress
                + 0.17 * legal_press
                + 0.12 * stack_score
                + 0.08 * fico_score
            )
            .clip(0, 1)
            .round(4)
        )
        return df
