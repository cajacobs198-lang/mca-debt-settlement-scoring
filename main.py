"""
main.py — MCA Debt Settlement Lead Scoring Engine

Usage:
  python main.py --full    # train + score (default)
  python main.py --train   # train only
  python main.py --score   # score only
  python main.py --api     # FastAPI server
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.loader import DebtSettlementIngestionPipeline
from src.features.engineer import DebtSettlementFeatureEngineer
from src.models.trainer import DebtSettlementTrainer
from src.models.scorer import DebtSettlementScorer
from src.utils.config import PipelineConfig
from src.utils.logger import get_logger

logger = get_logger("main")


def run_training(cfg: PipelineConfig) -> dict:
    t0 = time.time()
    logger.info("━" * 60)
    logger.info("  MCA DEBT SETTLEMENT — TRAINING PIPELINE")
    logger.info("━" * 60)

    df = DebtSettlementIngestionPipeline(cfg).run()
    fe = DebtSettlementFeatureEngineer(cfg)
    df = fe.derive(df)
    X, y = fe.get_X_y(df)
    prep = fe.build_preprocessor(X)

    trainer = DebtSettlementTrainer(cfg, prep)
    metrics = trainer.train(X, y)
    trainer.save()

    imp = trainer.get_feature_importance(X)
    logger.info(f"\nTop 15 Feature Importances:\n{imp.head(15).to_string(index=False)}")
    logger.info(
        f"\n✓ Training complete in {time.time()-t0:.1f}s — AUC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}"
    )
    return metrics


def run_scoring(cfg: PipelineConfig) -> Path:
    t0 = time.time()
    logger.info("━" * 60)
    logger.info("  MCA DEBT SETTLEMENT — SCORING PIPELINE")
    logger.info("━" * 60)

    import pandas as pd

    proc = cfg.processed_data_path
    if not proc.exists():
        df = DebtSettlementIngestionPipeline(cfg).run()
    else:
        df = pd.read_csv(proc, parse_dates=cfg.ingestion["date_columns"])
        logger.info(f"Loaded {len(df):,} processed leads")

    fe = DebtSettlementFeatureEngineer(cfg)
    df = fe.derive(df)
    mp = cfg.model_artifact_path
    if not mp.exists():
        raise FileNotFoundError(f"No model at {mp}. Run --train first.")

    pipeline = DebtSettlementTrainer.load(mp)
    scorer = DebtSettlementScorer(cfg, pipeline)
    scored = scorer.score(df)
    out = scorer.save_output(scored)

    preview = [
        "lead_id",
        "business_name",
        "industry",
        "total_mca_balance",
        "payment_to_revenue_ratio",
        "months_delinquent",
        "urgency_score",
        "enroll_probability",
        "score_tier",
    ]
    avail = [c for c in preview if c in scored.columns]
    logger.info(
        f"\nTop 10 Scored Leads:\n{scored[avail].head(10).to_string(index=False)}"
    )
    logger.info(f"\n✓ Scoring complete in {time.time()-t0:.1f}s — output: {out}")
    return out


def run_api(cfg: PipelineConfig):
    try:
        import uvicorn
    except ImportError:
        logger.error("pip install uvicorn")
        sys.exit(1)
    h, p = cfg.api.get("host", "0.0.0.0"), cfg.api.get("port", 8000)
    logger.info(f"API → http://{h}:{p}  |  Docs → http://{h}:{p}/docs")
    uvicorn.run("src.api.app:app", host=h, port=p, reload=False)


def main():
    parser = argparse.ArgumentParser(
        description="MCA Debt Settlement Lead Scoring Engine"
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    if not any([args.train, args.score, args.api]):
        args.full = True

    cfg = PipelineConfig()

    if args.api:
        run_api(cfg)
        return

    if args.train or args.full:
        metrics = run_training(cfg)
        mp = cfg.output_path.parent / "metrics.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, indent=2))
        logger.info(f"Metrics → {mp}")

    if args.score or args.full:
        run_scoring(cfg)


if __name__ == "__main__":
    main()
