import argparse
import json
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

MODEL_REGISTRY = {
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
}


def load_dataset(name: str):
    if name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
    elif name == "wine":
        data = load_wine(as_frame=True)
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    return data.data, data.target, list(data.target_names)


def compute_roc_auc(y_true, y_proba):
    if y_proba.shape[1] == 2:
        return roc_auc_score(y_true, y_proba[:, 1])
    return roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")


def plot_model_comparison(summary_df: pd.DataFrame, save_path: str):
    metrics = ["Accuracy", "F1_Macro", "ROC_AUC"]
    x = np.arange(len(summary_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, metric in enumerate(metrics):
        means = summary_df[f"{metric}_Mean"].values
        stds = summary_df[f"{metric}_Std"].values
        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=metric.replace("_", " "),
        )

    ax.set_ylabel("Score (Mean ± Std across CV Folds)")
    ax.set_title("Baseline Model Comparison (Stratified K-Fold CV)")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Model"].values)
    ax.set_ylim(0.80, 1.02)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, model_name: str, save_path: str):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Normalized Confusion Matrix — {model_name}")
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def run_benchmark(config_path: str = "configs/experiment_config.json"):
    with open(config_path, "r") as f:
        config = json.load(f)

    seed = config["random_seed"]
    cv_folds = config["cv_folds"]
    results_dir = config["results_dir"]
    use_mlflow = config.get("use_mlflow", True) and MLFLOW_AVAILABLE

    np.random.seed(seed)
    os.makedirs(results_dir, exist_ok=True)

    X, y, class_names = load_dataset(config["dataset"])
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    if use_mlflow:
        mlflow.set_experiment(config["experiment_name"])

    summary_rows = []
    raw_fold_rows = []
    best_model_name = None
    best_f1 = -1.0
    best_oof_true, best_oof_pred = None, None

    for model_name, model_cfg in config["models"].items():
        cls = MODEL_REGISTRY[model_cfg["class"]]
        params = model_cfg["params"]

        acc_scores, f1_scores, auc_scores = [], [], []
        train_times, infer_latencies_ms = [], []
        oof_true, oof_pred = [], []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", cls(**params)),
            ])

            t0 = time.perf_counter()
            pipeline.fit(X_train, y_train)
            train_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = pipeline.predict(X_val)
            infer_ms = ((time.perf_counter() - t1) / len(X_val)) * 1000.0
            y_proba = pipeline.predict_proba(X_val)

            acc = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred, average="macro")
            auc = compute_roc_auc(y_val, y_proba)

            acc_scores.append(acc)
            f1_scores.append(f1)
            auc_scores.append(auc)
            train_times.append(train_time)
            infer_latencies_ms.append(infer_ms)

            oof_true.extend(y_val.tolist())
            oof_pred.extend(y_pred.tolist())

            raw_fold_rows.append({
                "Model": model_name,
                "Fold": fold_idx,
                "Accuracy": acc,
                "F1_Macro": f1,
                "ROC_AUC": auc,
                "Train_Time_Sec": train_time,
                "Infer_Latency_ms": infer_ms,
            })

        mean_acc, std_acc = np.mean(acc_scores), np.std(acc_scores)
        mean_f1, std_f1 = np.mean(f1_scores), np.std(f1_scores)
        mean_auc, std_auc = np.mean(auc_scores), np.std(auc_scores)
        mean_train = np.mean(train_times)
        mean_infer = np.mean(infer_latencies_ms)

        summary_rows.append({
            "Model": model_name,
            "Accuracy_Mean": mean_acc,
            "Accuracy_Std": std_acc,
            "F1_Macro_Mean": mean_f1,
            "F1_Macro_Std": std_f1,
            "ROC_AUC_Mean": mean_auc,
            "ROC_AUC_Std": std_auc,
            "Train_Time_Sec": mean_train,
            "Infer_Latency_ms": mean_infer,
        })

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_model_name = model_name
            best_oof_true = oof_true
            best_oof_pred = oof_pred

        if use_mlflow:
            with mlflow.start_run(run_name=model_name):
                mlflow.log_param("dataset", config["dataset"])
                mlflow.log_param("cv_folds", cv_folds)
                mlflow.log_param("random_seed", seed)
                mlflow.log_params(params)
                mlflow.log_metric("accuracy_mean", mean_acc)
                mlflow.log_metric("accuracy_std", std_acc)
                mlflow.log_metric("f1_macro_mean", mean_f1)
                mlflow.log_metric("f1_macro_std", std_f1)
                mlflow.log_metric("roc_auc_mean", mean_auc)
                mlflow.log_metric("train_time_sec", mean_train)
                mlflow.log_metric("infer_latency_ms", mean_infer)

    summary_df = pd.DataFrame(summary_rows).sort_values("F1_Macro_Mean", ascending=False)
    raw_df = pd.DataFrame(raw_fold_rows)

    # Save CSV logs & timestamped JSON snapshot
    summary_csv = os.path.join(results_dir, "experiment_summary.csv")
    raw_csv = os.path.join(results_dir, "experiment_folds.csv")
    summary_df.to_csv(summary_csv, index=False)
    raw_df.to_csv(raw_csv, index=False)

    snapshot = {
        "timestamp": datetime.utcnow().isoformat(),
        "config": config,
        "best_model": best_model_name,
        "summary": summary_df.to_dict(orient="records"),
    }
    with open(os.path.join(results_dir, "run_snapshot.json"), "w") as f:
        json.dump(snapshot, f, indent=2)

    # Save publication-ready plots
    comp_plot = os.path.join(results_dir, "model_comparison.png")
    cm_plot = os.path.join(results_dir, "best_model_cm.png")
    plot_model_comparison(summary_df, comp_plot)
    plot_confusion_matrix(best_oof_true, best_oof_pred, class_names, best_model_name, cm_plot)

    # Save IEEE/ACM-ready LaTeX table
    latex_df = pd.DataFrame({
        "Model": summary_df["Model"],
        "Accuracy": summary_df.apply(lambda r: f"{r['Accuracy_Mean']:.3f} ± {r['Accuracy_Std']:.3f}", axis=1),
        "F1-Macro": summary_df.apply(lambda r: f"{r['F1_Macro_Mean']:.3f} ± {r['F1_Macro_Std']:.3f}", axis=1),
        "ROC-AUC": summary_df.apply(lambda r: f"{r['ROC_AUC_Mean']:.3f} ± {r['ROC_AUC_Std']:.3f}", axis=1),
        "Train (s)": summary_df["Train_Time_Sec"].map(lambda x: f"{x:.3f}"),
        "Latency (ms)": summary_df["Infer_Latency_ms"].map(lambda x: f"{x:.3f}"),
    })
    latex_path = os.path.join(results_dir, "results_table.tex")
    with open(latex_path, "w") as f:
        f.write(latex_df.to_latex(index=False, escape=False))

    # Log artifacts to the top-performing MLflow run
    if use_mlflow:
        with mlflow.start_run(run_name="Benchmark_Artifacts"):
            mlflow.log_artifact(summary_csv)
            mlflow.log_artifact(comp_plot)
            mlflow.log_artifact(cm_plot)
            mlflow.log_artifact(latex_path)

    print(f"\nBenchmark complete! Best model: {best_model_name} (F1-Macro: {best_f1:.4f})")
    print(f"Artifacts saved to: {results_dir}/")
    return summary_df, latex_path, comp_plot, cm_plot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReproBench ML Experimentation Harness")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.json",
        help="Path to JSON experiment configuration file.",
    )
    args = parser.parse_args()
    run_benchmark(args.config)