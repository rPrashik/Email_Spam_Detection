# Email Spam Detection System

A local portfolio prototype that classifies email as Ham or Spam. A Streamlit interface sends manual email, CSV batches, and EML uploads to a FastAPI service. The service uses the frozen Linear SVM model from the companion notebook and saves prediction metadata in SQLite.

The problem is binary text classification. Given an email's subject and body, the system predicts whether it resembles labeled spam or legitimate mail. The five pages cover single-message review, CSV batch scoring and downloads, EML analysis, prediction analytics, and model performance.

## Model development

The [development notebook](Email_Spam_Detection.ipynb) uses the historical Enron-Spam corpus, with **33,716** original records and **29,010** after removing empty and duplicate messages. It uses a stratified train/validation/test split. The publication notebook retains the training code and evaluation results and omits saved corpus previews.

| Baseline model | Validation accuracy | Validation F1 |
| --- | ---: | ---: |
| Linear SVM | 98.94% | 98.95% |
| Logistic Regression | 98.60% | 98.61% |
| Multinomial Naive Bayes | 98.30% | 98.30% |
| Random Forest | 97.98% | 97.99% |
| XGBoost | 96.74% | 96.80% |

The notebook used stratified five-fold cross-validation on the training split for the top three baseline models. GridSearchCV optimized F1 by varying `C` for Linear SVM and Logistic Regression and `alpha` for Naive Bayes. The selected Linear SVM uses `C=1` and was fit on 24,658 train-plus-validation records. The held-out test set contains 4,352 records.

The backend joins the subject and body with a space and strips the outer whitespace, matching the notebook. It imports the original `clean_text()` and `extract_features()` from the export. The fitted pipeline uses word unigrams and bigrams across 20,000 TF-IDF features and nine MaxAbs-scaled statistical features from the raw combined email. Startup verifies the fitted estimator type, class order, feature schema, vocabulary size, model parameters and scikit-learn version. The tests compare local decisions against the fitted pipeline and verify consistency across reloads.

The **20,009 total features** include counts of characters, words, URLs, email addresses, digits, special characters, exclamation marks, and currency symbols, plus the uppercase ratio.

| Held-out Enron-Spam metric | Value |
| --- | ---: |
| Accuracy | 99.24% |
| Precision | 98.95% |
| Recall | 99.54% |
| F1 | 99.24% |
| ROC-AUC | 0.9996 |

| Actual ↓ / Predicted → | Ham | Spam |
| --- | ---: | ---: |
| Ham | 2,151 | 23 |
| Spam | 10 | 2,168 |

The notebook reports identical predictions before and after serialization for all 4,352 held-out emails. The local project contains the model and notebook but lacks the held-out dataset, so local verification covers loading and inference consistency. Exported Colab inference averaged 13.29 ms with a P95 of 16.03 ms.

**Model limitations.** The local model reproduced the notebook's manual check of **9 correct out of 15 (60%)**, including **six legitimate emails flagged as spam**. Short, modern legitimate emails are a known weakness. Held-out Enron-Spam metrics describe that historical split. Independent evaluation on modern emails and a near-duplicate leakage audit are pending. SVM decision scores are margins, not calibrated probabilities. A positive score maps to Spam (1), and zero or a negative score maps to Ham (0). Analytics report prediction counts and latency. Accuracy requires labeled ground truth.

## Architecture and features

- **Streamlit, Requests and Plotly** provide manual analysis, CSV preview and result download, EML analysis, prediction analytics with paginated history, and a model performance page.
- **FastAPI, Uvicorn and Pydantic** validate requests and serve the model over localhost. Model initialization runs once per server process. Batch prediction uses a single vectorized pipeline call.
- **Joblib, scikit-learn, pandas, NumPy and SciPy** load and run the original export.
- **SQLite** stores ID, timestamp, class, margin, latency, character and word counts, source, and model version. The API uses parameterized queries and transactions. Batch inserts are atomic.

```mermaid
flowchart LR
    Browser["Local browser"] --> UI["Streamlit · five pages"]
    UI -->|"HTTP"| API["FastAPI · seven endpoints"]
    API --> Pipeline["Preprocessing → TF-IDF + statistics → Linear SVM"]
    Model["Frozen Joblib artifact"] --> Pipeline
    API --> DB[("SQLite · prediction metadata")]
```

## Application screenshots

Captured from the Docker stack using synthetic messages and verification traffic.

| Email Analysis | Batch Email Analysis |
| --- | --- |
| ![Single-email prediction](screenshots/docker/email-analysis.png) | ![CSV batch results and download](screenshots/docker/batch-analysis.png) |
| **EML File Analysis** | **Analytics Dashboard** |
| ![EML classification and text extraction](screenshots/docker/eml-analysis.png) | ![Prediction counts and activity](screenshots/docker/analytics.png) |
| **Model Performance** | **Swagger API documentation** |
| ![Held-out evaluation and model limitations](screenshots/docker/model-performance.png) | ![Swagger listing the seven API operations](screenshots/docker/swagger.png) |

## Windows setup and startup

Clone this repository and run from the project root in PowerShell. The local environment was verified on Python 3.12.10. The export records Python 3.13.18 and scikit-learn 1.6.1. The five model dependency versions are pinned exactly as exported, and `requirements.txt` also pins the application and test dependencies used in local verification.

```powershell
git clone https://github.com/rPrashik/Email_Spam_Detection.git
Set-Location Email_Spam_Detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # Optional, for a new local configuration
```

Start the API and frontend from separate PowerShell terminals.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8502
```

Open [Streamlit](http://127.0.0.1:8502) and [Swagger UI](http://127.0.0.1:8000/docs). Streamlit uses 8502 because 8501 was occupied on the verification machine. To change the API port, pass it to Uvicorn and set `SPAM_API_URL` in `.env`. To change the Streamlit port, pass `--server.port` to Streamlit.

The API serves its Swagger UI 5.36.0 assets locally with their license and notices. The interactive documentation works offline. [Swagger UI distribution](https://www.npmjs.com/package/swagger-ui-dist/v/5.36.0)

Set `SPAM_DB_PATH` to change the SQLite location. The defaults are 50,000 characters per combined email, 100 emails per batch, and 1 MiB per EML or application-validated CSV upload. Override them using `SPAM_MAX_CHARS`, `SPAM_MAX_BATCH`, and `SPAM_MAX_UPLOAD`. Streamlit also has a separate 5 MiB transport ceiling. If increasing the application upload limit above that ceiling, update `.streamlit/config.toml`.

## API

| Endpoint | Input and response |
| --- | --- |
| `GET /health` | Ready status, or 503 if initialization failed |
| `GET /model-info` | Exported model metadata and configured limits |
| `POST /predict` | JSON with `subject`, `body`, or both, returning one prediction |
| `POST /predict/batch` | JSON with an `emails` array of the same objects, returning predictions in input order |
| `POST /predict/eml` | Multipart field `file` with an `.eml`, returning a prediction and the extracted subject and body for immediate display |
| `GET /history` | Paginated metadata. Defaults are `page=1` and `page_size=20`, with a maximum page size of 100 |
| `GET /analytics` | Total, Spam and Ham counts, average processing latency, and daily activity in UTC |

Prediction objects include a UUID, class, decision score, processing time in milliseconds, model version, UTC timestamp, source, and character and word counts. Batch processing time is the mean inference time per email in that batch. Errors use HTTP 413 for size or batch limits, 415 for an unsupported file extension, 422 for invalid input or unusable EML content, and 503 for service or storage failures.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body '{"subject":"Project update","body":"Please review the agenda for tomorrow."}'
```

CSV uploads accept UTF-8 with either `subject,body` or a single `text` header. Downloads contain prediction metadata and the CSV record number.

## Privacy and local security

The SQLite database contains only prediction metadata. Raw subjects, message bodies, upload content, and filenames are excluded from the database and application logs. The EML response returns extracted text to the requesting session. MIME parsing prefers plain text, falls back to extracting text from HTML, and excludes attachment bodies. The application does not fetch email URLs, render email HTML, or execute content. Structured logs record startup, storage errors, sources and aggregate request counts. Uvicorn startup disables access logging. Only the trusted local Joblib artifact is loaded. Keep replacement serialized artifacts under your control.

The services bind to localhost. The Streamlit server makes its own HTTP requests and does not need browser cross-origin API access. Public use requires authentication, rate limiting and deployment security controls.

## Tests and local performance

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.benchmark --iterations 100 --batch-size 100
.\.venv\Scripts\python.exe -m scripts.benchmark --api-url http://127.0.0.1:8000
```

The tests use isolated temporary databases. The local suite passed all 19 tests. FastAPI's test client emitted an upstream Starlette deprecation warning for HTTPX. A Chrome verification run exercised all five Streamlit pages, including manual analysis and clear, CSV upload and download, EML extraction, history and analytics, and the performance panel. Screenshots are available locally in `screenshots/`.

Local Windows measurements used 10 warm-ups and 100 timed iterations for each path with short synthetic emails. The API benchmark used a separate SQLite database. Passing `--api-url` writes synthetic prediction rows to that server's configured database.

| Measurement | Mean | Median | P95 | Throughput |
| --- | ---: | ---: | ---: | ---: |
| Single model inference | 2.002 ms | 1.970 ms | 2.295 ms | 499.5 emails/s |
| Model inference, batch of 100 | 6.804 ms | 6.467 ms | 9.437 ms | 14,697.3 emails/s |
| Single HTTP API round trip | 12.769 ms | 12.231 ms | 18.657 ms | 78.3 emails/s |

Model inference includes preprocessing, feature assembly and scoring. The HTTP round trip also includes transport, validation, response serialization and SQLite writes. The model file is 399,364 bytes. Model loading with verification took 76.67 ms after Python imports. A separate cold Uvicorn run took 2.11 s from process launch to the first successful health response.

## Run with Docker Desktop

Use Docker Desktop in Linux-container mode and the Docker Compose plugin. The verified stack ran on Docker Desktop 4.80.0, Engine 29.6.1, and Compose 5.1.4. Both images use Python 3.12.16 on a digest-pinned Debian Trixie slim base. Streamlit sends server-side HTTP requests to `http://backend:8000` through the project's dedicated bridge network. Compose starts Streamlit after FastAPI reports ready. Both published ports bind to the Windows loopback interface.

Run these commands in PowerShell from the project root.

```powershell
docker version
docker compose version
docker compose config --quiet
docker compose build
# Use these overrides if the native services already occupy 8000 and 8502.
$env:SPAM_BACKEND_PORT = '8003'
$env:SPAM_FRONTEND_PORT = '8503'
docker compose up -d --wait
docker compose ps
docker compose logs --tail 40 backend frontend
Invoke-RestMethod "http://127.0.0.1:$env:SPAM_BACKEND_PORT/health"
Invoke-RestMethod "http://127.0.0.1:$env:SPAM_FRONTEND_PORT/_stcore/health"
```

With the overrides above, open [Streamlit](http://127.0.0.1:8503) and [Swagger](http://127.0.0.1:8003/docs). The default ports are 8502 and 8000. The `SPAM_BACKEND_PORT` and `SPAM_FRONTEND_PORT` values affect only host publishing. Compose sets the internal API URL and database path. The three `SPAM_MAX_*` variables in `.env.example` retain their native application meanings. Keep confidential configuration in an ignored `.env` file. Compose reads its interpolation values without copying that file into either image.

The backend writes SQLite to a Compose-managed `predictions` volume at `/app/data`. It starts with a separate history from native `data/predictions.sqlite3`. Restart, stop/start, and `docker compose down` preserve the named volume. Leave the volume in place when updating the images. Use SQLite's backup API for a consistent backup while the application is active, including changes held in WAL.

```powershell
docker compose restart
docker compose stop
docker compose start
# Remove the containers and network while preserving prediction history.
docker compose down
```

Both services run under UID/GID 10001 with a read-only root filesystem, dropped capabilities, no-new-privileges, and a bounded writable temporary directory. The database directory is writable by the backend user through the named volume. The Compose limits are 2 CPU cores and 1 GiB per service. A Docker context allowlist excludes local databases, logs, screenshots, notebooks, environments, and credentials. The backend image contains the trusted model and locally served Swagger assets. Python runtime packages and their Linux dependencies are pinned. The build validates dependencies with `pip check` and then removes the package installer from the runtime images.

### Container verification commands

Use a distinct project and ports for synthetic traffic so the normal container history stays separate. The first command targets a test-only image stage.

```powershell
docker build -f Dockerfile.backend --target test -t email-spam-backend:test .
docker run --rm --network none email-spam-backend:test

$env:SPAM_BACKEND_PORT = '8004'
$env:SPAM_FRONTEND_PORT = '8504'
docker compose -p email-spam-verification up -d --no-build --wait
.\.venv\Scripts\python.exe -m scripts.verify_docker --api-url http://127.0.0.1:8004 --state data/docker-test-ids.json
docker compose -p email-spam-verification restart backend
docker compose -p email-spam-verification up -d --wait
.\.venv\Scripts\python.exe -m scripts.verify_docker --api-url http://127.0.0.1:8004 --state data/docker-test-ids.json --check-persistence
docker compose -p email-spam-verification stop
docker compose -p email-spam-verification start --wait
.\.venv\Scripts\python.exe -m scripts.verify_docker --api-url http://127.0.0.1:8004 --state data/docker-test-ids.json --check-persistence

Get-Content -Raw scripts/benchmark.py | docker compose -p email-spam-verification exec -T backend python -
.\.venv\Scripts\python.exe -m scripts.benchmark --http-only --api-url http://127.0.0.1:8004
docker compose -p email-spam-verification stats --no-stream
docker compose -p email-spam-verification stop
```

If the CLI cannot reach the Engine, open Docker Desktop and check `docker context ls` and `docker version`. If a port conflicts, choose unused host ports and recreate the containers with the override variables set. If the backend stays unhealthy, inspect its startup logs and check that the named volume is writable by UID 10001. If the frontend fails to connect, run `docker compose ps` and confirm the backend is healthy and both services share the application network.

### Verified Docker behavior

All 19 tests passed in the backend test image with the existing Starlette HTTPX warning. The Linux runtime matched Windows class labels and SVM margins on representative inputs within a tolerance of `1e-9`. The original notebook, model artifact, preprocessing file, and native SQLite file passed SHA-256 preservation checks.

The isolated smoke test exercised all seven API endpoints, invalid input, batch and upload restrictions, safe EML parsing, and 24 concurrent prediction requests. SQLite retained synthetic predictions through a backend restart, Compose stop/start, and image recreation. Integrity checks passed after concurrent writes, and the synthetic email marker was absent from SQLite files and service logs. Chrome exercised the five Streamlit pages, CSV download, and same-origin Swagger resources. Updated screenshots are in `screenshots/docker/`.

### Image scan and release gate

Trivy 0.77.0 scanned the final Linux images on 9 December 2026. Docker Scout required sign-in, so Trivy scanned local image archives against its public vulnerability database.

| Image | Critical | High | Medium | Findings with a listed fixed version |
| --- | ---: | ---: | ---: | ---: |
| Backend | 0 | 47 | 55 | 0 |
| Frontend | 0 | 47 | 55 | 0 |

The counts are package findings. A single advisory can affect multiple packages. Both images use a patched Debian 13 slim base, updated packaging tools at build time, and omit pip and its vendored installer from the final runtime filesystem. The remaining findings are in Debian packages, including util-linux and SQLite components. Rebuild and rescan when updated Debian packages or a refreshed base image are available. Review the remaining high findings before public deployment. JSON reports are in `data/docker-scans/runtime/`. Trivy findings depend on advisory database coverage and package identification. The scan does not assess runtime exploitability, application logic, or comprehensive coverage of deployed JavaScript bundles.

### Docker measurements

Measurements are from Docker Desktop on Windows with Linux/amd64 containers. Each latency path used 10 warm-ups and 100 measured iterations. Model timings were measured inside the backend. HTTP timings were measured from Windows over the published port and included SQLite persistence. The native results are the previous Windows benchmark.

| Measurement | Native Windows | Docker |
| --- | ---: | ---: |
| Single model mean | 2.002 ms | 2.485 ms |
| Single model median | 1.970 ms | 2.366 ms |
| Single model P95 | 2.295 ms | 3.298 ms |
| Batch of 100 mean | 6.804 ms | 7.295 ms |
| Batch of 100 median / P95 | 6.467 / 9.437 ms | 6.967 / 9.367 ms |
| Batch model throughput | 14,697.3 emails/s | 13,707.8 emails/s |
| Single HTTP mean | 12.769 ms | 13.483 ms |
| Single HTTP median | 12.231 ms | 12.425 ms |
| Single HTTP P95 | 18.657 ms | 19.047 ms |
| Sequential single-email HTTP throughput | 78.3 emails/s | 74.2 emails/s |
| Model load and verification | 76.67 ms | 140.84 ms |
| Model file size | 399,364 bytes | 399,364 bytes |

Docker Engine reported 173.03 MB for the backend image and 348.09 MB for the frontend, for a combined listed size of 521.12 MB before shared-layer deduplication. Building the patched Trixie images took 106.04 s. The final cached rebuild took 8.26 s. Uvicorn began listening 2.07 s after its container started, versus 2.11 s from process launch to the first successful health response in the previous native test. Streamlit began listening after 1.34 s. The regular five-second probes first reported healthy after 5.42 s and 5.39 s, respectively. Compose took 14.05 s to recreate the stack and report both healthy.

A separate 12-second resource sample used four concurrent prediction clients while Chrome switched between analytics and model performance. The run completed 1,303 writes. In three Docker Stats samples, the backend reached 133.0 MiB and 101.44% CPU, and the frontend reached 131.5 MiB and 71.84% CPU. Docker reports 100% CPU as approximately one logical core. SQLite passed its integrity check with 3,977 accumulated synthetic records. Measurements are host- and workload-specific.

## Free cloud demo

The cloud deployment uses Render's **native Python** Web Service and Streamlit Community Cloud. Use the `cloud-demo` branch for both services. The Docker configuration above is for local use. Render's `RENDER` environment marker also forces demo mode, even if the demo setting is omitted.

### Review before sharing

Both pinned cloud Python dependency sets installed from Linux Python 3.12 wheels, passed `pip check`, and returned no known advisories in a PyPI-based `pip-audit` scan on 10 December 2026. Linux tests also loaded the frozen scikit-learn 1.6.1 model. This is a Python dependency result. The previous Trivy findings cover the local Docker images. Render uses a provider-managed Debian 12 runtime, and the actual hosted OS packages and Streamlit runtime have not been independently scanned. Review the managed runtime and run the hosted smoke checks below before sharing a public link.

Demo mode disables SQLite initialization, writes, shared analytics, and prediction history. Email content is processed for the active request and interface session. Use only synthetic messages. The API requires a server-side bearer secret for all prediction routes and enforces a shared rolling quota of 30 prediction requests per minute per process, 20 emails per batch, 10,000 characters per email, and a 256 KiB EML limit. The rate limit applies to the whole demo, including traffic from Streamlit visitors. Local Swagger assets and schema endpoints are disabled in demo mode.

### 1. Prepare the shared secret

Generate a new value locally and store it in the two hosting dashboards. Keep it out of Git and browser-side code.

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 2. Render backend

Use **New → Blueprint** and select `rPrashik/Email_Spam_Detection`, branch `cloud-demo`, and `render.yaml`. Supply `SPAM_API_SECRET` when prompted. For a manual setup, use **New → Web Service** with the same repository and the following values. If you previously created a Docker service, leave it suspended while testing the native configuration, or switch its source and runtime in **Settings → Build → Source → Edit**. Saving a runtime change can start a deployment. [Render runtime settings](https://render.com/docs/native-runtimes)

| Dashboard field | Value |
| --- | --- |
| Runtime | Python 3 |
| Branch | `cloud-demo` |
| Plan | Free |
| Root directory | Blank |
| Build command | `python -m pip install -c requirements-docker-constraints.txt -r requirements-backend.txt && python -m pip check` |
| Start command | `python -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT" --workers 1 --no-access-log --limit-concurrency 16` |
| Health check path | `/health` |
| Auto-deploy | Off |

| Render environment variable | Value |
| --- | --- |
| `PYTHON_VERSION` | `3.12.16` |
| `SPAM_DEMO_MODE` | `true` |
| `SPAM_API_SECRET` | Generated secret |
| `SPAM_MAX_CHARS` | `10000` |
| `SPAM_MAX_BATCH` | `20` |
| `SPAM_MAX_UPLOAD` | `262144` |
| `SPAM_RATE_LIMIT_PER_MINUTE` | `30` |

Render provides `PORT`. The demo needs no paid plan, database, or persistent disk. Copy the base HTTPS URL displayed by Render once the service is live. Confirm `GET /health` returns `{"status":"ready"}`, `GET /model-info` reports `"demo_mode":true`, an unauthenticated `POST /predict` returns 401, and `GET /history` and `GET /analytics` return 404.

### 3. Streamlit frontend

Create or update an app in Streamlit Community Cloud. Choose repository `rPrashik/Email_Spam_Detection`, branch `cloud-demo`, entrypoint `frontend/app.py`, and Python **3.12**. In **Advanced settings → Secrets** or **App settings → Secrets**, enter:

```toml
SPAM_API_URL = "https://REPLACE-WITH-YOUR-RENDER-HOST.onrender.com"
SPAM_API_SECRET = "REPLACE-WITH-THE-SAME-GENERATED-SECRET"
SPAM_DEMO_MODE = "true"
```

The backend URL is the base URL, with no `/health` suffix. Streamlit uses `frontend/requirements.txt` to resolve frontend dependencies. The secret stays in Streamlit's server process and goes to Render over HTTPS. The dashboard launches the equivalent of `streamlit run frontend/app.py`. Check all five pages with synthetic data, including one CSV download, one EML result, the disabled analytics notice, and the limits on the model performance page. Free Render instances can spin down while idle. The first request after idle time can take longer. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Render free tier](https://render.com/docs/free)

### Run the cloud configuration locally

Set the same demo secret in both terminals via an ignored `.env` file. Set `SPAM_DEMO_MODE=true` and the Render limits above in that file. For the local frontend use `SPAM_API_URL=http://127.0.0.1:8006`.

```powershell
$env:PORT = '8006'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port $env:PORT --workers 1 --no-access-log --limit-concurrency 16
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8506
.\.venv\Scripts\python.exe -m pytest -q
```

## Deployment preparation

For an initial private deployment, run one FastAPI instance and one Streamlit instance on a Linux container host behind an HTTPS reverse proxy. Expose only the authenticated frontend unless clients explicitly require the API. Use a managed identity provider or an authenticated proxy, enforce API and upload rate limits, and keep Docker's service-discovery URL on the private network. Store the backend volume on durable local block storage with tested backups and sufficient room for SQLite WAL growth. Protect credentials in a host secret store or an ignored environment file, and restrict access to prediction metadata.

For a small private trial, start sizing at 2 vCPUs and 2 GiB RAM for the application host, with at least 5 GiB of available application storage beyond the OS. That is an initial estimate based on the observed short workload and 521 MB listed image size. Reserve additional capacity for backups, WAL growth and retained logs, and repeat load tests before committing to a host size or full use of both services' CPU quotas.

Set `SPAM_MAX_CHARS`, `SPAM_MAX_BATCH`, and `SPAM_MAX_UPLOAD` to match proxy limits. Set the frontend's `SPAM_API_URL` to the internal backend DNS name if the services are deployed outside this Compose project. Set `SPAM_DB_PATH` to a file in the writable persistent mount. Monitor health, latency percentiles, request errors, CPU and memory, volume capacity, and SQLite lock failures. Collect structured logs with controlled access and retention. Keep the payload out of proxy logs as well.

Treat dependency and base-image scanning, remediation or documented review of findings, backup recovery and load testing as release gates. The prototype also needs independent evaluation before use as part of an email security workflow.

## Future work

- Evaluate on an independent dataset, improve dataset diversity and short-email generalization, and audit near-duplicate leakage.
- Explore probability calibration, explainable AI and deep learning.
- Add MLflow experiment tracking and prepare public deployment with authentication, rate limiting and infrastructure security controls.
