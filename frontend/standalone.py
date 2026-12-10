"""Streamlit Community Cloud entry point using the project's fitted predictor."""

import logging
import sys
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic

import streamlit as st
from pydantic import ValidationError

# Streamlit adds the entry point's directory to sys.path. The model lives in the repository root.
if __name__ == "__main__":
    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from backend.eml import parse_eml
from backend.predictor import Predictor
from backend.schemas import EmailInput
from frontend.app import run_app

LIMITS = {"max_chars": 10_000, "max_batch": 20, "max_upload": 256 * 1024}
HISTORY_SIZE = 200
logger = logging.getLogger(__name__)


class DemoLimit(ValueError):
    pass


@dataclass
class DemoSession:
    predictions: deque = field(default_factory=lambda: deque(maxlen=HISTORY_SIZE))
    submissions: deque = field(default_factory=deque)

    def analytics(self):
        rows = tuple(self.predictions)
        total = len(rows)
        spam = sum(row["predicted_class"] == "Spam" for row in rows)
        days = Counter(row["timestamp"][:10] for row in rows)
        return {
            "total": total, "spam": spam, "ham": total - spam,
            "average_latency_ms": sum(row["processing_ms"] for row in rows) / max(total, 1),
            "activity": [{"day": day, "count": count} for day, count in sorted(days.items())],
        }

    def history(self, page):
        start = (page - 1) * 20
        return {"items": list(reversed(self.predictions))[start:start + 20]}


class DemoEngine:
    def __init__(self, predictor, *, per_session=10, global_limit=30, clock=monotonic):
        self.predictor = predictor
        self.per_session = per_session
        self.global_limit = global_limit
        self.clock = clock
        self.submissions = deque()
        self.inference_lock = Lock()

    @contextmanager
    def submission(self, session):
        if not self.inference_lock.acquire(blocking=False):
            raise DemoLimit("The demo is busy. Try again in a few seconds.")
        try:
            now = self.clock()
            for queue in (self.submissions, session.submissions):
                while queue and now - queue[0] >= 60:
                    queue.popleft()
            if len(session.submissions) >= self.per_session or len(self.submissions) >= self.global_limit:
                raise DemoLimit("Prediction limit reached. Try again in a minute.")
            self.submissions.append(now)
            session.submissions.append(now)
            yield
        finally:
            self.inference_lock.release()

    def score(self, session, emails, source):
        if not 1 <= len(emails) <= LIMITS["max_batch"]:
            raise DemoLimit(f'Provide between 1 and {LIMITS["max_batch"]} emails.')
        texts = [EmailInput.model_validate(email).text for email in emails]
        if any(len(text) > LIMITS["max_chars"] for text in texts):
            raise DemoLimit(f'An email exceeds the {LIMITS["max_chars"]:,}-character limit.')
        predictions = self.predictor.predict(texts, source)
        session.predictions.extend(predictions)
        return predictions


@st.cache_resource(show_spinner="Loading the trained spam detector…")
def load_engine():
    return DemoEngine(Predictor())


def dispatch(session, engine, method, route, **kwargs):
    """Match the UI's existing request and response shapes in the same process."""
    if method == "GET":
        if route == "/analytics":
            return session.analytics()
        if route == "/history":
            return session.history(kwargs.get("params", {}).get("page", 1))
        if route == "/model-info":
            return {**engine.predictor.metadata, "limits": LIMITS.copy()}
    if method == "POST":
        with engine.submission(session):
            if route == "/predict":
                return engine.score(session, [kwargs["json"]], "manual")[0]
            if route == "/predict/batch":
                return engine.score(session, kwargs["json"]["emails"], "CSV")
            if route == "/predict/eml":
                _, raw, _ = kwargs["files"]["file"]
                if len(raw) > LIMITS["max_upload"]:
                    raise DemoLimit("The EML file exceeds the 256 KiB upload limit.")
                try:
                    subject, body = parse_eml(raw)
                except ValueError as exc:
                    raise DemoLimit(str(exc)) from exc
                prediction = engine.score(session, [{"subject": subject, "body": body}], "EML")[0]
                return {"prediction": prediction, "subject": subject, "body": body}
    raise RuntimeError("Unknown demo request.")


def request(method, route, **kwargs):
    if "demo_session" not in st.session_state:
        st.session_state.demo_session = DemoSession()
    session = st.session_state.demo_session
    try:
        engine = None if route in {"/analytics", "/history"} else load_engine()
        return dispatch(session, engine, method, route, **kwargs)
    except ValidationError:
        st.error("Enter a non-empty subject or email body.")
    except DemoLimit as exc:
        st.error(str(exc))
    except Exception as exc:
        logger.error("Demo request failed (%s).", type(exc).__name__)
        st.error("The spam detector is temporarily unavailable.")
    return None


if __name__ == "__main__":
    run_app(request, demo=True, session_history=True, character_limit=LIMITS["max_chars"])
