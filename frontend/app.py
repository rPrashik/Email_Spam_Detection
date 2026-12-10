import csv
import io
import os
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

COLORS = {"Spam": "#AE4336", "Ham": "#176D62"}


def configuration(name, default=""):
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


def api(method, route, *, base_url, secret, demo, **kwargs):
    if demo and method == "POST" and not secret:
        st.error("The demo is missing its server-side API configuration.")
        return None
    if secret and not (base_url.startswith("https://") or urlsplit(base_url).hostname in {"127.0.0.1", "localhost"}):
        st.error("The configured backend needs HTTPS.")
        return None
    headers = {"Authorization": f"Bearer {secret}"} if method == "POST" and secret else {}
    try:
        response = requests.request(method, base_url + route, headers=headers,
                                    timeout=(5, 75 if demo else 30), allow_redirects=False, **kwargs)
        if not response.ok:
            st.error(response.json().get("detail", "The API could not complete the request."))
            return None
        return response.json()
    except (requests.RequestException, ValueError):
        st.error("The API could not be reached or returned an invalid response. Please try again shortly.")
        return None


def result(prediction):
    (st.error if prediction["predicted_class"] == "Spam" else st.success)(
        prediction["predicted_class"]
    )
    score, latency, chars, words = st.columns(4)
    score.metric("SVM decision score", f'{prediction["decision_score"]:+.4f}')
    latency.metric("Processing time", f'{prediction["processing_ms"]:.2f} ms')
    chars.metric("Characters", prediction["char_count"])
    words.metric("Words", prediction["word_count"])
    st.caption("Positive scores indicate Spam. Zero and negative scores indicate Ham. "
               "The decision score is a model margin and is not a calibrated probability.")


def manual(api, *, character_limit=None):
    st.header("Email Analysis")
    examples = {
        "Legitimate example": ("Project update", "Hi Maya, I revised the project notes. Can we review them tomorrow?"),
        "Spam example": ("Claim your cash prize", "WIN $5000 NOW! Visit https://example.invalid to claim your reward."),
        "Clear": ("", ""),
    }

    def fill(label):
        st.session_state.subject, st.session_state.body = examples[label]
        st.session_state.pop("manual_result", None)

    for column, label in zip(st.columns(3), examples):
        column.button(label, on_click=fill, args=(label,))
    with st.form("manual"):
        subject = st.text_input("Subject", key="subject", max_chars=character_limit)
        body = st.text_area("Email body", key="body", height=180, max_chars=character_limit)
        submitted = st.form_submit_button("Analyze Email", type="primary")
    if submitted:
        st.session_state.pop("manual_result", None)
        if not (subject.strip() or body.strip()):
            st.warning("Enter a subject or email body.")
        else:
            st.session_state.manual_result = api("POST", "/predict", json={"subject": subject, "body": body})
    if st.session_state.get("manual_result"):
        result(st.session_state.manual_result)


def read_csv(upload, limits):
    if upload.size > limits["max_upload"]:
        raise ValueError("The CSV exceeds the upload size limit.")
    reader = csv.reader(io.StringIO(upload.getvalue().decode("utf-8-sig"), newline=""), strict=True)
    headers = [header.strip().lower() for header in next(reader, [])]
    if len(headers) != len(set(headers)) or set(headers) not in ({"subject", "body"}, {"text"}):
        raise ValueError("Use subject and body columns, or a single text column.")
    rows = []
    for number, row in enumerate(reader, start=2):
        if len(row) != len(headers):
            raise ValueError(f"CSV record {number} has the wrong number of fields.")
        values = dict(zip(headers, row))
        email = {"subject": values.get("subject", ""), "body": values.get("body", values.get("text", ""))}
        content = f'{email["subject"]} {email["body"]}'.strip()
        if not content.strip() or len(content) > limits["max_chars"]:
            raise ValueError(f"CSV record {number} is empty or exceeds the character limit.")
        rows.append(email)
        if len(rows) > limits["max_batch"]:
            raise ValueError(f'A batch supports up to {limits["max_batch"]} emails.')
    if not rows:
        raise ValueError("Add at least one email to the CSV.")
    return rows


def batch(api, *, upload_size_mb=None):
    st.header("Batch Email Analysis")
    st.caption("Upload a UTF-8 CSV with subject and body columns or a single text column.")
    upload = st.file_uploader("CSV file", type=["csv"], max_upload_size=upload_size_mb,
                              on_change=lambda: st.session_state.pop("batch_result", None))
    if upload is None:
        return
    info = api("GET", "/model-info")
    if info is None:
        return
    try:
        rows = read_csv(upload, info["limits"])
    except (ValueError, csv.Error) as exc:
        st.error(str(exc))
        return
    st.dataframe(pd.DataFrame(rows).head(10), width="stretch", hide_index=True)
    if st.button("Analyze batch", type="primary"):
        st.session_state.batch_result = api("POST", "/predict/batch", json={"emails": rows})
    predictions = st.session_state.get("batch_result")
    if predictions:
        frame = pd.DataFrame(predictions)
        frame.insert(0, "csv_record", range(2, len(frame) + 2))
        spam, ham = st.columns(2)
        spam.metric("Spam", int(frame.predicted_class.eq("Spam").sum()))
        ham.metric("Ham", int(frame.predicted_class.eq("Ham").sum()))
        st.dataframe(frame, width="stretch", hide_index=True)
        st.download_button("Download predictions", frame.to_csv(index=False), "predictions.csv", "text/csv")


def eml(api, *, upload_size_mb=None, transient_preview=False):
    st.header("EML File Analysis")
    upload = st.file_uploader("Email file", type=["eml"], max_upload_size=upload_size_mb,
                              on_change=lambda: st.session_state.pop("eml_result", None))
    preview = None
    if upload and st.button("Analyze EML", type="primary"):
        preview = api(
            "POST", "/predict/eml", files={"file": ("message.eml", upload.getvalue(), "message/rfc822")}
        )
        st.session_state.eml_result = (
            {"prediction": preview["prediction"]} if preview and transient_preview else preview
        )
    data = st.session_state.get("eml_result")
    if data:
        result(data["prediction"])
        preview = preview if transient_preview else data
        if preview:
            with st.expander("Extracted message"):
                st.text(preview["subject"])
                st.text(preview["body"])


def analytics(api, *, session_history=False, disabled=False):
    st.header("Analytics Dashboard")
    if disabled:
        st.info("Shared prediction history and analytics are disabled in this public demo.")
        return
    if session_history:
        st.caption("This session only. The dashboard shows up to your latest 200 predictions.")
    data = api("GET", "/analytics")
    if data is None:
        return
    for col, label, value in zip(st.columns(4), ["Total predictions", "Spam", "Ham", "Average latency"],
                                 [data["total"], data["spam"], data["ham"], f'{data["average_latency_ms"]:.2f} ms']):
        col.metric(label, value)
    st.caption("Counts reflect model predictions. Measuring accuracy requires verified labels.")
    if data["total"]:
        distribution, activity = st.columns(2)
        distribution.plotly_chart(px.pie(
            names=["Spam", "Ham"], values=[data["spam"], data["ham"]], hole=0.56,
            color=["Spam", "Ham"], color_discrete_map=COLORS, title="Prediction distribution"
        ), width="stretch")
        activity.plotly_chart(px.bar(
            data["activity"], x="day", y="count", title="Daily prediction activity",
            labels={"day": "Date (UTC)", "count": "Predictions"}, color_discrete_sequence=[COLORS["Ham"]]
        ), width="stretch")
    st.subheader("Prediction history")
    page = st.number_input("Page", min_value=1, max_value=max(1, (data["total"] + 19) // 20), step=1)
    history = api("GET", "/history", params={"page": page})
    if history is not None:
        if history["items"]:
            st.dataframe(history["items"], width="stretch", hide_index=True)
        else:
            st.info("No predictions saved yet.")


def performance(api):
    st.header("Model Performance")
    info = api("GET", "/model-info")
    if info is None:
        return
    st.subheader("Model limitations")
    st.warning(f'Manual verification classified {info["manual_verification_accuracy"]:.0%} of 15 examples correctly. '
               "Six legitimate examples were flagged as spam. Short modern legitimate emails are a known weakness.")
    st.write("Enron-Spam is a historical email dataset. Independent dataset evaluation and near-duplicate leakage "
             "verification are pending. Decision scores are not calibrated probabilities.")
    st.subheader("Held-out Enron-Spam results")
    st.write(f'{info["model_name"]} · v{info["model_version"]} · C = {info["hyperparameters"]["C"]}')
    for col, (name, value) in zip(st.columns(5), info["test_metrics"].items()):
        col.metric(name.replace("_", " ").title(), f"{value:.4f}" if name == "roc_auc" else f"{value:.2%}")
    dataset, matrix = st.columns(2)
    dataset.table(pd.DataFrame({
        "Measure": ["Original emails", "Cleaned emails", "Training emails", "Test emails", "TF-IDF features",
                    "Statistical features", "Total features", "Colab average", "Colab P95"],
        "Value": [f'{info[key]:,}' for key in ("original_samples", "cleaned_samples", "training_samples",
                  "testing_samples", "tfidf_features", "statistical_features", "total_features")]
                 + [f'{info["inference_metrics"][key]:.2f} ms' for key in ("average_latency_ms", "p95_latency_ms")],
    }))
    matrix.plotly_chart(px.imshow(
        info["confusion_matrix"], x=["Ham", "Spam"], y=["Ham", "Spam"], text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Emails"},
        color_continuous_scale="Teal", title="Held-out confusion matrix"
    ), width="stretch")


def run_app(request, *, demo=False, session_history=False, character_limit=None):
    st.set_page_config(page_title="Email Spam Detection System", layout="wide")
    upload_limit = 1 if session_history else None
    pages = {
        "Email Analysis": partial(manual, character_limit=character_limit),
        "Batch Email Analysis": partial(batch, upload_size_mb=upload_limit),
        "EML File Analysis": partial(eml, upload_size_mb=upload_limit, transient_preview=session_history),
        "Analytics Dashboard": partial(analytics, session_history=session_history, disabled=demo and not session_history),
        "Model Performance": performance,
    }
    st.title("Email Spam Detection System")
    if demo:
        st.warning("Public demo — use synthetic emails only. Do not paste or upload real or confidential messages.")
    pages[st.sidebar.radio("Navigation", pages)](request)


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    demo = str(configuration("SPAM_DEMO_MODE", "false")).lower() == "true"
    run_app(partial(api, base_url=str(configuration("SPAM_API_URL", "http://127.0.0.1:8000")).rstrip("/"),
                    secret=str(configuration("SPAM_API_SECRET")), demo=demo), demo=demo)
