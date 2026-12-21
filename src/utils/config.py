"""src/utils/config.py"""

import yaml
from pathlib import Path
from typing import Any

_CONFIG_PATH = Path(__file__).parents[2] / "configs" / "pipeline.yaml"


def load_config(path: Path = _CONFIG_PATH) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


class PipelineConfig:
    def __init__(self, config: dict | None = None):
        self._cfg = config or load_config()

    @property
    def paths(self) -> dict:
        return self._cfg["paths"]

    @property
    def ingestion(self) -> dict:
        return self._cfg["ingestion"]

    @property
    def features(self) -> dict:
        return self._cfg["features"]

    @property
    def model(self) -> dict:
        return self._cfg["model"]

    @property
    def scoring(self) -> dict:
        return self._cfg["scoring"]

    @property
    def api(self) -> dict:
        return self._cfg.get("api", {})

    @property
    def raw_data_path(self) -> Path:
        return Path(self.paths["raw_data"])

    @property
    def processed_data_path(self) -> Path:
        return Path(self.paths["processed_data"])

    @property
    def output_path(self) -> Path:
        return Path(self.paths["output"])

    @property
    def model_artifact_path(self) -> Path:
        return Path(self.paths["model_artifact"])

    @property
    def db_path(self) -> Path:
        return Path(self.paths["database"])
