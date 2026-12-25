"""
tests/test_all.py
-----------------
Full test suite: ingestion, feature engineering, model training, scoring.
"""

import sys
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.utils.config import PipelineConfig
from src.features.engineer import DebtSettlementFeatureEngineer
from src.models.trainer import DebtSettlementTrainer
from src.models.scorer import DebtSettlementScorer


# ── Shared fixture helpers ───────────────────────────────────────────────────


def make_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n_pos = rng.integers(1, 4, n)
    rev = rng.integers(15_000, 120_000, n).astype(float)
    bal = (rev * rng.uniform(1.0, 4.0, n)).round(-2)
    deb = (rev / 22 * rng.uniform(0.3, 1.4, n)).round(0)
    return pd.DataFrame(
        {
            "lead_id": [f"DS{i:05d}" for i in range(n)],
            "business_name": [f"Biz {i}" for i in range(n)],
            "owner_name": [f"Owner {i}" for i in range(n)],
            "contact_email": [f"o{i}@biz{i}.com" for i in range(n)],
            "phone": ["555-0000"] * n,
            "state": rng.choice(["FL", "TX", "NY", "CA"], n),
            "industry": rng.choice(
                [
                    "Restaurant / Food Service",
                    "Construction / Contractor",
                    "Retail (General)",
                ],
                n,
            ),
            "time_in_business_months": rng.integers(6, 120, n),
            "n_mca_positions": n_pos,
            "total_mca_balance": bal,
            "total_daily_ach_debit": deb,
            "primary_funder": rng.choice(
                ["Rapid Finance", "Yellowstone Capital", "Unknown"], n
            ),
            "has_personal_guarantee": rng.integers(0, 2, n),
            "confessions_of_judgment": rng.integers(0, 3, n),
            "has_ucc_lien": rng.integers(0, 2, n),
            "monthly_gross_revenue": rev,
            "monthly_debt_service": (deb * 22).round(0),
            "payment_to_revenue_ratio": (deb * 22 / rev).clip(0, 3).round(3),
            "debt_to_revenue_ratio": (bal / rev).clip(0, 15).round(3),
            "avg_daily_balance": rng.integers(0, 15_000, n).astype(float),
            "nsf_count_90d": rng.integers(0, 12, n),
            "ach_reversals_90d": rng.integers(0, 6, n),
            "bank_account_frozen": rng.integers(0, 2, n),
            "months_delinquent": rng.integers(1, 12, n),
            "in_default": rng.integers(0, 2, n),
            "has_active_lawsuit": rng.integers(0, 2, n),
            "has_judgment": rng.integers(0, 2, n),
            "has_bank_levy_threatened": rng.integers(0, 2, n),
            "owner_fico": rng.integers(450, 720, n).astype(float),
            "est_settlement_savings_pct": rng.uniform(0.25, 0.55, n).round(3),
            "est_settlement_amount": (bal * 0.55).round(-2),
            "lead_source": rng.choice(
                ["Google Ads (Search)", "Facebook / Meta Ads"], n
            ),
            "called_in": rng.integers(0, 2, n),
            "completed_consultation": rng.integers(0, 2, n),
            "provided_bank_statements": rng.integers(0, 2, n),
            "urgency_score": rng.integers(0, 5, n),
            "days_since_inquiry": rng.integers(0, 30, n),
            "hardship_trigger": rng.choice(
                ["Over-leveraged (too many MCAs)", "Revenue decline / slow season"], n
            ),
            "prior_relief_attempt": rng.choice(
                ["None", "Called creditors directly"], n
            ),
            "submitted_at": ["2024-06-01"] * n,
            "enrolled": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def cfg(tmp_path):
    c = PipelineConfig()
    c._cfg["paths"]["raw_data"] = str(tmp_path / "leads.csv")
    c._cfg["paths"]["processed_data"] = str(tmp_path / "processed.csv")
    c._cfg["paths"]["database"] = str(tmp_path / "leads.db")
    c._cfg["paths"]["output"] = str(tmp_path / "scored.csv")
    c._cfg["paths"]["model_artifact"] = str(tmp_path / "model.pkl")
    c._cfg["model"]["n_iter"] = 2
    c._cfg["model"]["cv_folds"] = 2
    return c


@pytest.fixture
def fe(cfg):
    return DebtSettlementFeatureEngineer(cfg)


@pytest.fixture
def prepared(cfg):
    df = make_df(200)
    fe = DebtSettlementFeatureEngineer(cfg)
    df = fe.derive(df)
    X, y = fe.get_X_y(df)
    prep = fe.build_preprocessor(X)
    return df, X, y, prep, fe


# ── Ingestion ────────────────────────────────────────────────────────────────


class TestIngestion:
    def test_dedup_removes_dupes(self, cfg, tmp_path):
        from src.ingestion.loader import DebtSettlementIngestionPipeline

        df = make_df(50)
        pd.concat([df, df.head(10)], ignore_index=True).to_csv(
            tmp_path / "leads.csv", index=False
        )
        result = DebtSettlementIngestionPipeline(cfg).run()
        assert len(result) <= 50

    def test_hard_disqualify_low_balance(self, cfg, tmp_path):
        from src.ingestion.loader import DebtSettlementIngestionPipeline

        df = make_df(40)
        df.loc[:4, "total_mca_balance"] = 5_000  # below min
        df.to_csv(tmp_path / "leads.csv", index=False)
        result = DebtSettlementIngestionPipeline(cfg).run()
        assert (result["total_mca_balance"] >= 10_000).all()

    def test_hard_disqualify_not_delinquent(self, cfg, tmp_path):
        from src.ingestion.loader import DebtSettlementIngestionPipeline

        df = make_df(40)
        df.loc[:4, "months_delinquent"] = 0
        df.to_csv(tmp_path / "leads.csv", index=False)
        result = DebtSettlementIngestionPipeline(cfg).run()
        assert (result["months_delinquent"].fillna(1) > 0).all()

    def test_missing_required_columns_raises(self, cfg, tmp_path):
        from src.ingestion.loader import DebtSettlementIngestionPipeline

        make_df(20).drop(columns=["enrolled"]).to_csv(
            tmp_path / "leads.csv", index=False
        )
        with pytest.raises(ValueError, match="Required columns missing"):
            DebtSettlementIngestionPipeline(cfg).run()

    def test_sqlite_raw_leads_created(self, cfg, tmp_path):
        from src.ingestion.loader import DebtSettlementIngestionPipeline

        make_df(20).to_csv(tmp_path / "leads.csv", index=False)
        DebtSettlementIngestionPipeline(cfg).run()
        conn = sqlite3.connect(tmp_path / "leads.db")
        tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)[
            "name"
        ].tolist()
        conn.close()
        assert "raw_leads" in tables


# ── Feature Engineering ──────────────────────────────────────────────────────


class TestFeatures:
    def test_all_derived_columns_present(self, fe):
        df = fe.derive(make_df(50))
        for col in [
            "balance_tier",
            "payment_stress_tier",
            "delinquency_tier",
            "daily_debit_to_revenue_ratio",
            "positions_per_year_in_business",
            "debt_relief_savings_opportunity",
            "bank_stress_score",
            "legal_pressure_score",
            "engagement_score",
            "financial_distress_index",
        ]:
            assert col in df.columns, f"Missing: {col}"

    def test_scores_in_0_1_range(self, fe):
        df = fe.derive(make_df(100))
        for col in [
            "bank_stress_score",
            "legal_pressure_score",
            "engagement_score",
            "financial_distress_index",
            "debt_relief_savings_opportunity",
        ]:
            assert df[col].between(0, 1).all(), f"{col} out of [0,1]"

    def test_high_nsf_raises_bank_stress(self, fe):
        df_lo = make_df(10)
        df_lo["nsf_count_90d"] = 0
        df_lo["ach_reversals_90d"] = 0
        df_hi = make_df(10)
        df_hi["nsf_count_90d"] = 20
        df_hi["ach_reversals_90d"] = 10
        assert (
            fe.derive(df_lo)["bank_stress_score"].mean()
            < fe.derive(df_hi)["bank_stress_score"].mean()
        )

    def test_lawsuit_raises_legal_pressure(self, fe):
        df_no = make_df(10)
        df_no[["has_active_lawsuit", "has_judgment", "has_bank_levy_threatened"]] = 0
        df_yes = make_df(10)
        df_yes[["has_active_lawsuit", "has_judgment", "has_bank_levy_threatened"]] = 1
        assert (
            fe.derive(df_no)["legal_pressure_score"].mean()
            < fe.derive(df_yes)["legal_pressure_score"].mean()
        )

    def test_delinquency_tier_covers_all_buckets(self, fe):
        df = make_df(10)
        df["months_delinquent"] = [0, 1, 2, 4, 7, 13, 0, 1, 3, 6]
        result = fe.derive(df)
        assert "30_days" in result["delinquency_tier"].values
        assert "90_days" in result["delinquency_tier"].values
        assert "12_months" in result["delinquency_tier"].values

    def test_no_target_in_X(self, fe):
        df = fe.derive(make_df(50))
        X, y = fe.get_X_y(df)
        assert "enrolled" not in X.columns
        assert len(X) == len(y)

    def test_preprocessor_no_nan(self, fe):
        df = fe.derive(make_df(100))
        X, _ = fe.get_X_y(df)
        prep = fe.build_preprocessor(X)
        out = prep.fit_transform(X)
        assert not np.isnan(out).any()


# ── Model & Scorer ───────────────────────────────────────────────────────────


class TestModel:
    def test_train_returns_valid_metrics(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        metrics = trainer.train(X, y)
        assert 0 <= metrics["roc_auc"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_model_saves_and_loads(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        trainer.train(X, y)
        path = trainer.save()
        assert path.exists()
        loaded = DebtSettlementTrainer.load(path)
        assert loaded.predict_proba(X[:5]).shape == (5, 2)

    def test_importances_sum_to_one(self, cfg, prepared):
        _, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        trainer.train(X, y)
        imp = trainer.get_feature_importance(X)
        assert abs(imp["importance"].sum() - 1.0) < 0.01

    def test_scores_in_0_1(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        scorer = DebtSettlementScorer(
            cfg, DebtSettlementTrainer.load(cfg.model_artifact_path)
        )
        scored = scorer.score(df)
        assert scored["enroll_probability"].between(0, 1).all()

    def test_tiers_are_valid(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        scorer = DebtSettlementScorer(
            cfg, DebtSettlementTrainer.load(cfg.model_artifact_path)
        )
        scored = scorer.score(df)
        assert set(scored["score_tier"].unique()).issubset({"hot", "warm", "cold"})

    def test_output_csv_contains_required_cols(self, cfg, prepared):
        df, X, y, prep, _ = prepared
        trainer = DebtSettlementTrainer(cfg, prep)
        trainer.train(X, y)
        trainer.save()
        scorer = DebtSettlementScorer(
            cfg, DebtSettlementTrainer.load(cfg.model_artifact_path)
        )
        out = scorer.save_output(scorer.score(df))
        result = pd.read_csv(out)
        assert "enroll_probability" in result.columns
        assert "score_tier" in result.columns
        assert "financial_distress_index" in result.columns


# ── API eligibility ──────────────────────────────────────────────────────────


@pytest.fixture
def score_request(cfg, fe, monkeypatch):
    import asyncio
    from tempfile import SpooledTemporaryFile

    from fastapi import UploadFile

    from src.api import app as api

    seen = []

    class FixedModel:
        def predict_proba(self, features):
            seen.extend(features["total_mca_balance"].tolist())
            return np.tile([0.25, 0.75], (len(features), 1))

    monkeypatch.setattr(api, "cfg", cfg)
    monkeypatch.setattr(api, "_fe", fe, raising=False)
    monkeypatch.setattr(api, "_scorer", DebtSettlementScorer(cfg, FixedModel()))

    def submit(df, mode):
        if mode == "csv":
            with SpooledTemporaryFile() as stream:
                stream.write(df.to_csv(index=False).encode())
                stream.seek(0)
                result = asyncio.run(api.score_csv(UploadFile(file=stream)))
        else:
            batch = api.BatchScoreRequest(leads=df.to_dict(orient="records"))
            result = api.score_leads(batch).model_dump()
        return result, seen

    return submit


@pytest.mark.parametrize("mode", ["json", "csv"])
def test_api_uses_batch_eligibility(cfg, score_request, mode):
    from src.ingestion.loader import DebtSettlementIngestionPipeline

    df = make_df(4)
    df.loc[0, "total_mca_balance"] = 9999
    df.loc[1, ["total_mca_balance", "monthly_gross_revenue"]] = [10000, 8000]
    df.loc[2, "monthly_gross_revenue"] = 7999
    df.loc[3, "months_delinquent"] = 0

    result, seen = score_request(df, mode)
    assert not cfg.db_path.exists()
    assert seen == [10000]
    assert result["count"] == 1
    assert result["scored"][0]["score_tier"] == "hot"
    assert result["disqualified"] == [
        {"row": 1, "lead_id": "DS00000", "failed_fields": ["total_mca_balance"]},
        {"row": 3, "lead_id": "DS00002", "failed_fields": ["monthly_gross_revenue"]},
        {"row": 4, "lead_id": "DS00003", "failed_fields": ["months_delinquent"]},
    ]

    df.to_csv(cfg.raw_data_path, index=False)
    ingested = DebtSettlementIngestionPipeline(cfg).run()
    assert [r["lead_id"] for r in result["scored"]] == ingested["lead_id"].tolist()


@pytest.mark.parametrize("mode", ["json", "csv"])
def test_api_reports_missing_fields_without_scoring(cfg, score_request, mode):
    df = make_df(1).drop(columns=["months_delinquent", "lead_id"])
    df.loc[0, "monthly_gross_revenue"] = 0
    result, seen = score_request(df, mode)
    assert not cfg.db_path.exists()
    assert seen == []
    assert result["count"] == 0
    assert result["scored"] == []
    assert result["disqualified"] == [
        {
            "row": 1,
            "lead_id": None,
            "failed_fields": ["monthly_gross_revenue", "months_delinquent"],
        }
    ]
