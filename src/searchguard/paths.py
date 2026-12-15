"""Project paths resolved from this file, so scripts work from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
EXTERNAL = DATA / "external"          # downloaded raw data (git-ignored)
PROCESSED = DATA / "processed"        # derived Parquet/DuckDB (git-ignored)
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"        # trained models (git-ignored)


def resolve(path_like: str | Path) -> Path:
    """Interpret relative paths in configs as relative to the project root."""
    p = Path(path_like)
    return p if p.is_absolute() else ROOT / p
