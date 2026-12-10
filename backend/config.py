import os
from dataclasses import dataclass, field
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
    demo_mode: bool = field(default_factory=lambda: any(
        os.getenv(name, "").lower() == "true" for name in ("SPAM_DEMO_MODE", "RENDER")
    ))
    api_secret: str = field(default_factory=lambda: os.getenv("SPAM_API_SECRET", ""), repr=False)
    rate_limit: int = int(os.getenv("SPAM_RATE_LIMIT_PER_MINUTE", "30"))

    def __post_init__(self):
        if min(self.max_chars, self.max_batch, self.max_upload, self.rate_limit) < 1:
            raise ValueError("Prediction and rate limits must be positive.")
        if self.demo_mode and (len(self.api_secret) < 32 or not self.api_secret.isascii()
                               or not self.api_secret.isprintable() or " " in self.api_secret):
            raise ValueError("Demo mode requires SPAM_API_SECRET with at least 32 printable ASCII characters and no spaces.")
        if self.demo_mode and self.max_upload > 1048576 - 65536:
            # Keep the entire multipart request below the default 1 MiB file spool threshold.
            object.__setattr__(self, "max_upload", 1048576 - 65536)
