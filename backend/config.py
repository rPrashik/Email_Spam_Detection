import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "spam_model_export"
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    db_path: Path = ROOT / os.getenv("SPAM_DB_PATH", "data/predictions.sqlite3")
    max_chars: int = int(os.getenv("SPAM_MAX_CHARS", "50000"))
    max_batch: int = int(os.getenv("SPAM_MAX_BATCH", "100"))
    max_upload: int = int(os.getenv("SPAM_MAX_UPLOAD", "1048576"))

    def __post_init__(self):
        if min(self.max_chars, self.max_batch, self.max_upload) < 1:
            raise ValueError("Prediction limits must be positive.")
