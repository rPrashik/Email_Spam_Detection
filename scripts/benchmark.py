import argparse
from statistics import mean, median
from time import perf_counter

import numpy as np

from backend.config import EXPORT
from backend.predictor import Predictor

SAMPLES = [
    "Subject: Project handoff\nI updated the project files for our review tomorrow.",
    "Subject: Claim your prize\nWIN $5000! Act now at https://example.invalid.",
    "Subject: Meeting notes\nHere is the agenda for our catch-up later this week.",
]


def measure(operation, iterations, warmup=10):
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(iterations):
        start = perf_counter()
        operation()
        samples.append((perf_counter() - start) * 1000)
    return samples


def report(label, samples, batch_size=1):
    print(f"{label}: average {mean(samples):.3f} ms | median {median(samples):.3f} ms | "
          f"P95 {np.percentile(samples, 95):.3f} ms | {batch_size * 1000 / mean(samples):.1f} emails/s")


def main():
    parser = argparse.ArgumentParser(description="Benchmark local inference and optionally the live API.")
    parser.add_argument("--api-url", help="Prediction requests write synthetic metadata to this API database.")
    parser.add_argument("--http-only", action="store_true", help="Measure only HTTP from the calling host.")
    parser.add_argument("--iterations", default=100, type=int)
    parser.add_argument("--batch-size", default=100, type=int)
    args = parser.parse_args()
    if min(args.iterations, args.batch_size) < 1:
        parser.error("Iteration count and batch size must be positive.")
    if args.http_only and not args.api_url:
        parser.error("--http-only requires --api-url.")
    texts = [SAMPLES[i % len(SAMPLES)] for i in range(args.batch_size)]
    if not args.http_only:
        start = perf_counter()
        model = Predictor()
        print(f"Model load and verification: {(perf_counter() - start) * 1000:.2f} ms")
        print(f"Model artifact: {(EXPORT / 'spam_pipeline.joblib').stat().st_size:,} bytes")
        report("Single model inference", measure(lambda: model.infer(texts[:1]), args.iterations))
        report(f"Batch model inference ({len(texts)})", measure(lambda: model.infer(texts), args.iterations), len(texts))
    if args.api_url:
        import requests

        with requests.Session() as session:
            def predict():
                response = session.post(args.api_url.rstrip("/") + "/predict", json={"body": texts[0]}, timeout=10)
                response.raise_for_status()
                response.json()

            report("Single API round trip", measure(predict, args.iterations))


if __name__ == "__main__":
    main()
