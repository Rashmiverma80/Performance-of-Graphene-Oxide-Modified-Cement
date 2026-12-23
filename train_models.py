"""Leakage-free ML training & XAI precomputation CLI for GO-Concrete CS Predictor.

Delegates all training, cross-validation, metrics, and XAI computation to the shared
`src.pipeline` module so offline artifacts and Streamlit Cloud in-memory fallbacks
remain 100% identical with zero duplicated logic.
"""

from __future__ import annotations

import json

import joblib

from src.config import METRICS_PATH, MODEL_FILES, MODELS_DIR, XAI_CACHE_PATH
from src.pipeline import (
    load_and_clean_dataset,
    locate_and_prepare_dataset,
    train_and_compute_artifacts,
)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = locate_and_prepare_dataset(copy_if_fallback=True)
    df = load_and_clean_dataset(csv_path)
    print(f"Loaded & cleaned dataset from: {csv_path}")
    print(f"Verified shape: {df.shape} | Columns: {list(df.columns)}")

    models, summary_payload, precomputed_xai, _ = train_and_compute_artifacts(
        df=df, verbose=True
    )

    for name, model in models.items():
        out_file = MODELS_DIR / MODEL_FILES[name]
        joblib.dump(model, out_file, compress=3)

    joblib.dump(precomputed_xai, XAI_CACHE_PATH, compress=3)

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"\nSaved 6 serialized models -> {MODELS_DIR}")
    print(f"Saved metrics summary     -> {METRICS_PATH}")
    print(f"Saved precomputed XAI     -> {XAI_CACHE_PATH}")
    print("Top-4 SHAP features & interactions:")
    for item in precomputed_xai["top4_interactions"]:
        print(
            f"  {item['feature_name']} (colored by {item['partner_name']}, "
            f"|r|={item['interaction_corr']:.3f})"
        )
    print("\nTraining & precomputation pipeline completed successfully!")


if __name__ == "__main__":
    main()
