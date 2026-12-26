import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from config.settings import METRICS, SETTINGS
from src.hopsworks_client import StoreClient


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, out_dim: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(seq_len, len(X)):
        xs.append(X[i - seq_len : i])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _train_lstm_1d(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 25) -> np.ndarray:
    torch.manual_seed(42)
    seq_len = min(8, max(2, len(X_train) // 5))
    if len(X_train) <= seq_len + 2 or len(X_val) == 0:
        return np.full(len(X_val), float(np.mean(y_train)))

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)

    X_comb = np.vstack([X_tr_s[-seq_len:], X_va_s])
    y_comb = np.concatenate([y_train[-seq_len:], y_val])

    X_tr_seq, y_tr_seq = _make_sequences(X_tr_s, y_train, seq_len=seq_len)
    X_va_seq, _ = _make_sequences(X_comb, y_comb, seq_len=seq_len)

    if len(X_tr_seq) == 0 or len(X_va_seq) == 0:
        return np.full(len(X_val), float(np.mean(y_train)))

    model = LSTMForecaster(input_dim=X_tr_seq.shape[-1], hidden_dim=24, out_dim=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    x_tensor = torch.tensor(X_tr_seq)
    y_tensor = torch.tensor(y_tr_seq).unsqueeze(-1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(x_tensor)
        loss = loss_fn(pred, y_tensor)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_va_seq)).squeeze(-1).numpy()
    return preds[: len(X_val)]


def run_training_pipeline() -> Dict[str, object]:
    store = StoreClient()
    df = store.read_group("weather_features_24h")
    if df.empty or "target_temperature_c" not in df.columns:
        from src.features import run_feature_pipeline

        df = run_feature_pipeline()

    labeled = df.dropna(subset=[f"target_{m}" for m in METRICS]).sort_values("timestamp").reset_index(drop=True)
    if len(labeled) < 30:
        from src.ingestion import run_ingestion
        from src.features import build_features

        clean = run_ingestion(backfill_days=14)
        df = build_features(clean)
        store.upsert_group("weather_features_24h", df, primary_key=["timestamp"])
        labeled = df.dropna(subset=[f"target_{m}" for m in METRICS]).sort_values("timestamp").reset_index(drop=True)

    feature_cols: List[str] = [
        c for c in labeled.columns
        if c not in {"timestamp", "target_timestamp", "city", "source"} and not c.startswith("target_")
    ]
    X_all = labeled[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    split_idx = int(len(labeled) * 0.8)
    X_train, X_val = X_all.iloc[:split_idx], X_all.iloc[split_idx:]

    results_rows = []
    shap_records = []
    best_models_summary = {}

    prev_summary_path = Path(SETTINGS.artifacts_dir) / "best_models.json"
    prev_best = json.loads(prev_summary_path.read_text(encoding="utf-8")) if prev_summary_path.exists() else {}

    for metric in METRICS:
        y_all = pd.to_numeric(labeled[f"target_{metric}"], errors="coerce").fillna(0.0).to_numpy()
        y_train, y_val = y_all[:split_idx], y_all[split_idx:]

        naive_val = pd.to_numeric(labeled[metric], errors="coerce").fillna(0.0).to_numpy()[split_idx:]
        naive_scores = _eval_metrics(y_val, naive_val)
        results_rows.append({"metric": metric, "model": "naive_24h_baseline", **naive_scores, "promoted": False})

        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        ridge_pred = ridge.predict(X_val)
        ridge_scores = _eval_metrics(y_val, ridge_pred)

        rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_val)
        rf_scores = _eval_metrics(y_val, rf_pred)

        lstm_pred = _train_lstm_1d(X_train.to_numpy(), y_train, X_val.to_numpy(), y_val)
        lstm_scores = _eval_metrics(y_val, lstm_pred)

        candidates = {
            "ridge": (ridge_scores, ridge),
            "random_forest": (rf_scores, rf),
            "lstm": (lstm_scores, None),
        }

        best_name, (best_scores, _) = min(candidates.items(), key=lambda kv: kv[1][0]["mae"])
        prior_best_mae = prev_best.get(metric, {}).get("val_mae", float("inf"))
        promoted = best_scores["mae"] <= prior_best_mae

        for m_name, (sc, _) in candidates.items():
            is_winner_promoted = promoted and (m_name == best_name)
            results_rows.append({"metric": metric, "model": m_name, **sc, "promoted": is_winner_promoted})
            store.register_model_metadata(
                model_name=m_name,
                metric=metric,
                val_mae=sc["mae"],
                val_rmse=sc["rmse"],
                val_r2=sc["r2"],
                promoted=is_winner_promoted,
                local_model_path=str(Path(SETTINGS.artifacts_dir) / f"{metric}_{m_name}.json"),
            )

        best_models_summary[metric] = {
            "model": best_name if promoted else prev_best.get(metric, {}).get("model", best_name),
            "val_mae": best_scores["mae"] if promoted else prev_best.get(metric, {}).get("val_mae", best_scores["mae"]),
            "val_rmse": best_scores["rmse"] if promoted else prev_best.get(metric, {}).get("val_rmse", best_scores["rmse"]),
            "val_r2": best_scores["r2"] if promoted else prev_best.get(metric, {}).get("val_r2", best_scores["r2"]),
            "naive_mae": naive_scores["mae"],
        }

        sample_X = X_val.tail(min(40, len(X_val)))
        if len(sample_X) > 0:
            explainer = shap.TreeExplainer(rf)
            shap_vals = explainer.shap_values(sample_X)
            mean_abs_shap = np.abs(shap_vals).mean(axis=0)
            top_idx = np.argsort(mean_abs_shap)[::-1][:8]
            for idx in top_idx:
                shap_records.append({
                    "metric": metric,
                    "feature": feature_cols[idx],
                    "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
                })

    eval_df = pd.DataFrame(results_rows)
    shap_df = pd.DataFrame(shap_records)
    eval_df.to_parquet(Path(SETTINGS.artifacts_dir) / "model_evaluations.parquet", index=False)
    if not shap_df.empty:
        shap_df.to_parquet(Path(SETTINGS.artifacts_dir) / "shap_explanations.parquet", index=False)
    prev_summary_path.write_text(json.dumps(best_models_summary, indent=2), encoding="utf-8")

    return {"evaluations": eval_df, "shap": shap_df, "best_models": best_models_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWeather training and evaluation pipeline")
    parser.add_argument("--reason", type=str, default="scheduled_daily")
    args = parser.parse_args()
    out = run_training_pipeline()
    print(f"Training completed ({args.reason}). Models evaluated: {len(out['evaluations'])}")