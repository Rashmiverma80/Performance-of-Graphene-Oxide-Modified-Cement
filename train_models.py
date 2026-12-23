"""Leakage-free ML training & portable zero-pickle artifact exporter.

Trains all 6 models with locked hyperparameters (`n_jobs=1`) and writes:
- `models/pso_xgboost.json` & `models/xgboost.json` (native XGBoost JSON)
- `models/precomputed_xai.npz` (compressed NumPy arrays, `allow_pickle=False`)
- `models/xai_meta.json` (feature names, Top-4 interaction partners, expected value)
- `models/metrics_summary.json` (precomputed Train/CV/Test metrics & Table 1 stats)
"""

from __future__ import annotations

from src.config import (
    METRICS_PATH,
    PSO_XGB_JSON_PATH,
    XAI_META_PATH,
    XAI_NPZ_PATH,
    XGB_JSON_PATH,
)
from src.pipeline import (
    load_and_clean_dataset,
    locate_and_prepare_dataset,
    save_portable_artifacts,
    train_and_compute_artifacts,
)


def main() -> None:
    csv_path = locate_and_prepare_dataset(copy_if_fallback=True)
    df = load_and_clean_dataset(csv_path)
    print(f"Loaded & cleaned dataset from: {csv_path}")
    print(f"Verified shape: {df.shape} | Columns: {list(df.columns)}")

    models, summary_payload, precomputed_xai, _ = train_and_compute_artifacts(
        df=df, verbose=True
    )

    save_portable_artifacts(models, summary_payload, precomputed_xai)

    print(f"\nSaved native XGBoost JSON -> {PSO_XGB_JSON_PATH.name}, {XGB_JSON_PATH.name}")
    print(f"Saved portable XAI NPZ    -> {XAI_NPZ_PATH.name} + {XAI_META_PATH.name}")
    print(f"Saved metrics summary     -> {METRICS_PATH.name}")
    print("Top-4 SHAP features & interactions:")
    for item in precomputed_xai["top4_interactions"]:
        print(
            f"  {item['feature_name']} (colored by {item['partner_name']}, "
            f"|r|={item['interaction_corr']:.3f})"
        )
    print("\nPortable training & precomputation pipeline completed successfully!")


if __name__ == "__main__":
    main()
