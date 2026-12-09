"""Exercise the published API with synthetic predictions in a verification volume."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from math import isclose
from pathlib import Path

import requests

from backend.predictor import Predictor
from backend.schemas import EmailInput

EXAMPLES = [
    {"subject": "Project notes", "body": "Hi team, please review the agenda."},
    {"subject": "Cash prize", "body": "WIN $5000! Claim now at https://example.invalid."},
    {"body": "Docker verification only. Synthetic marker: VERIFY_DOCKER_RAW_EMAIL"},
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--state", type=Path, required=True, help="File for the synthetic prediction IDs.")
    parser.add_argument("--check-persistence", action="store_true")
    args = parser.parse_args()
    base = args.api_url.rstrip("/")

    def call(method, route, status=200, **kwargs):
        response = requests.request(method, base + route, timeout=30, **kwargs)
        assert response.status_code == status, (route, response.status_code, status)
        return response

    def verify_history(ids):
        remaining = set(ids)
        page = 1
        while remaining:
            history = call("GET", "/history", params={"page": page, "page_size": 100}).json()
            assert "VERIFY_DOCKER_RAW_EMAIL" not in json.dumps(history)
            remaining.difference_update(item["prediction_id"] for item in history["items"])
            if page * history["page_size"] >= history["total"]:
                break
            page += 1
        assert ids and not remaining, "Synthetic prediction IDs missing from history."
        totals = call("GET", "/analytics").json()
        assert totals["total"] == history["total"] == totals["spam"] + totals["ham"]
        assert totals["total"] >= len(ids)

    assert call("GET", "/health").json() == {"status": "ready"}
    if args.check_persistence:
        verify_history(json.loads(args.state.read_text(encoding="utf-8")))
        print("Synthetic prediction IDs survived the service lifecycle.")
        return

    info = call("GET", "/model-info").json()
    local = Predictor()
    assert {key: info[key] for key in local.metadata} == local.metadata
    docs = call("GET", "/docs")
    assert "/swagger-assets/swagger-ui-bundle.js" in docs.text
    call("GET", "/swagger-assets/swagger-ui-bundle.js")
    initial_total = call("GET", "/analytics").json()["total"]
    limits = info["limits"]
    call("POST", "/predict", 422, json={"body": "   "})
    call("POST", "/predict", 413, json={"body": "x" * (limits["max_chars"] + 1)})
    call("POST", "/predict/batch", 413, json={"emails": [EXAMPLES[0]] * (limits["max_batch"] + 1)})
    call("POST", "/predict/eml", 415, files={"file": ("unsupported.txt", b"message")})
    call("POST", "/predict/eml", 422, files={"file": ("malformed.eml", b"no headers")})
    call("POST", "/predict/eml", 413, files={"file": ("large.eml", b"x" * (limits["max_upload"] + 1))})

    predictions = call("POST", "/predict/batch", json={"emails": EXAMPLES}).json()
    expected = local.predict([EmailInput(**item).text for item in EXAMPLES], "CSV")
    for actual, reference in zip(predictions, expected, strict=True):
        assert actual["predicted_class"] == reference["predicted_class"]
        assert isclose(actual["decision_score"], reference["decision_score"], abs_tol=1e-9, rel_tol=1e-9)
        assert actual["source"] == "CSV"

    email = EmailMessage()
    email["Subject"] = "Synthetic HTML test"
    email.set_content("<p>Visible text</p><script>attachmentLikeCode()</script>", subtype="html")
    email.add_attachment("Ignored attachment", filename="sample.txt")
    parsed = call("POST", "/predict/eml", files={"file": ("synthetic.eml", email.as_bytes())}).json()
    assert parsed["body"].strip() == "Visible text"
    assert parsed["prediction"]["source"] == "EML"

    def manual(_):
        row = call("POST", "/predict", json=EXAMPLES[2]).json()
        assert row["predicted_class"] == expected[2]["predicted_class"]
        assert isclose(row["decision_score"], expected[2]["decision_score"], abs_tol=1e-9, rel_tol=1e-9)
        return row["prediction_id"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(manual, range(24)))
    ids.extend(row["prediction_id"] for row in predictions)
    ids.append(parsed["prediction"]["prediction_id"])
    assert len(set(ids)) == len(ids)
    verify_history(ids)
    assert call("GET", "/analytics").json()["total"] == initial_total + len(ids)
    args.state.parent.mkdir(parents=True, exist_ok=True)
    args.state.write_text(json.dumps(ids), encoding="utf-8")
    print(f"Verified all seven routes, local score parity, upload limits, safe EML and {len(ids)} SQLite rows.")


if __name__ == "__main__":
    main()
