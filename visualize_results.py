import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# -------------------- Utils --------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

def load_runs_jsonl(jsonl_path: str):
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Không thấy file: {jsonl_path}")

    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            emb = obj.get("embedding", "Unknown")
            alg = obj.get("algorithm", "Unknown")
            metrics = obj.get("metrics", {}) or {}

            rows.append({
                "embedding": emb,
                "algorithm": alg,
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "auc": metrics.get("auc"),
            })

    df = pd.DataFrame(rows)
    # bỏ dòng thiếu metric bắt buộc
    df = df.dropna(subset=["precision", "recall"], how="any").copy()
    df["f1"] = df.apply(lambda r: safe_f1(float(r["precision"]), float(r["recall"])), axis=1)
    return df

def aggregate_models(df: pd.DataFrame):
    # gom theo (embedding, algorithm) → mean/std cho các metric
    agg = df.groupby(["embedding", "algorithm"]).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        precision_mean=("precision", "mean"),
        precision_std=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        n_runs=("f1", "count"),
    ).reset_index()

    # model_name để in top5
    agg["model_name"] = agg["algorithm"].astype(str) + "_" + agg["embedding"].astype(str)
    return agg

def ordered_unique(values, preferred_order=None):
    uniq = list(dict.fromkeys(values))
    if not preferred_order:
        return sorted(uniq)
    # đưa theo preferred_order trước, còn lại xếp sau
    out = [x for x in preferred_order if x in uniq]
    out += [x for x in uniq if x not in out]
    return out

# -------------------- Plotters --------------------
def plot_heatmap(matrix, row_labels, col_labels, title, cbar_label, save_path):
    plt.figure(figsize=(10, 6))
    im = plt.imshow(matrix, aspect="auto", vmin=0, vmax=1)

    plt.xticks(np.arange(len(col_labels)), col_labels, rotation=0)
    plt.yticks(np.arange(len(row_labels)), row_labels)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Thuật toán ML", fontsize=11)
    plt.ylabel("Embedding", fontsize=11)

    # annotate
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                text = "-"
            else:
                text = f"{val:.3f}"
            plt.text(j, i, text, ha="center", va="center", fontsize=9)

    cbar = plt.colorbar(im)
    cbar.set_label(cbar_label)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu: {save_path}")

def plot_f1_heatmap(agg: pd.DataFrame, out_dir: str):
    alg_order = ["DNN", "DT", "GMM", "LR", "RF", "XGB", "OPCT"]
    emb_order = ["TFIDF", "Word2Vec", "FastText", "SBERT"]

    algorithms = ordered_unique(agg["algorithm"].tolist(), alg_order)
    embeddings = ordered_unique(agg["embedding"].tolist(), emb_order)

    mat = np.full((len(embeddings), len(algorithms)), np.nan, dtype=float)
    for _, r in agg.iterrows():
        i = embeddings.index(r["embedding"])
        j = algorithms.index(r["algorithm"])
        mat[i, j] = float(r["f1_mean"])

    plot_heatmap(
        mat, embeddings, algorithms,
        title="Hình 1 - Heatmap F1-score (mean)\nSo sánh tổng thể hiệu năng các mô hình",
        cbar_label="F1-score",
        save_path=os.path.join(out_dir, "f1_heatmap.png")
    )

def plot_auc_heatmap(agg: pd.DataFrame, out_dir: str):
    alg_order = ["DNN", "DT", "GMM", "LR", "RF", "XGB", "OPCT"]
    emb_order = ["TFIDF", "Word2Vec", "FastText", "SBERT"]

    algorithms = ordered_unique(agg["algorithm"].tolist(), alg_order)
    embeddings = ordered_unique(agg["embedding"].tolist(), emb_order)

    mat = np.full((len(embeddings), len(algorithms)), np.nan, dtype=float)
    for _, r in agg.iterrows():
        i = embeddings.index(r["embedding"])
        j = algorithms.index(r["algorithm"])
        mat[i, j] = float(r["auc_mean"]) if pd.notna(r["auc_mean"]) else np.nan

    plot_heatmap(
        mat, embeddings, algorithms,
        title="Hình 2 - Heatmap AUC (mean)\nKhả năng phân biệt AI vs Human",
        cbar_label="AUC",
        save_path=os.path.join(out_dir, "auc_heatmap.png")
    )

def plot_top5_f1_bar(agg: pd.DataFrame, out_dir: str):
    top = agg.sort_values("f1_mean", ascending=False).head(5).copy()
    plt.figure(figsize=(10, 6))
    x = np.arange(len(top))
    y = top["f1_mean"].values
    plt.bar(x, y)
    plt.xticks(x, top["model_name"].tolist(), rotation=45, ha="right")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.title("Hình 3 - Top 5 mô hình theo F1-score", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Model (Algorithm_Embedding)")
    plt.ylabel("F1-score (mean)")

    for i, val in enumerate(y):
        plt.text(i, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, "top5_f1_bar.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu: {path}")

def find_prediction_csv(results_dir: str, embedding: str, algorithm: str):
    """
    Tìm file CSV dự đoán chứa true_label, y_prob.
    Nếu repo bạn đặt tên khác, sửa điều kiện match ở đây.
    """
    if not os.path.isdir(results_dir):
        return None

    candidates = []
    for fn in os.listdir(results_dir):
        if not fn.lower().endswith(".csv"):
            continue
        low = fn.lower()
        if algorithm.lower() in low and embedding.lower() in low:
            candidates.append(os.path.join(results_dir, fn))

    # ưu tiên file có chữ "pred" hoặc "prob"
    candidates.sort(key=lambda p: (("pred" not in os.path.basename(p).lower()) and ("prob" not in os.path.basename(p).lower()), p))
    return candidates[0] if candidates else None

def plot_best_model_confusion_matrix(agg: pd.DataFrame, results_dir: str, out_dir: str):
    best = agg.sort_values("f1_mean", ascending=False).head(1)
    if best.empty:
        print("Không có model để chọn best.")
        return

    embedding = best.iloc[0]["embedding"]
    algorithm = best.iloc[0]["algorithm"]
    model_name = best.iloc[0]["model_name"]
    best_f1 = float(best.iloc[0]["f1_mean"])

    csv_path = find_prediction_csv(results_dir, embedding, algorithm)
    if not csv_path:
        print(f"[SKIP] Không tìm thấy file CSV dự đoán cho {model_name}.")
        print("Bạn cần export file dự đoán (true_label, y_prob) từ module train để vẽ confusion matrix.")
        return

    df = pd.read_csv(csv_path)
    if "true_label" not in df.columns or "y_prob" not in df.columns:
        print(f"[SKIP] File {csv_path} thiếu cột true_label/y_prob.")
        return

    y_true = df["true_label"].astype(int).values
    y_prob = df["y_prob"].astype(float).values
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, aspect="auto")
    plt.xticks([0, 1], ["Human(0)", "AI(1)"])
    plt.yticks([0, 1], ["Human(0)", "AI(1)"])
    plt.title(f"Hình 4 - Confusion Matrix (best model)\n{model_name} | F1={best_f1:.3f}", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Dự đoán (Predicted)")
    plt.ylabel("Thực tế (Actual)")
    plt.colorbar()

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix_best.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu: {path} (nguồn CSV: {os.path.basename(csv_path)})")

# -------------------- Main --------------------
def main():
    import sys
    import io
    # Set UTF-8 encoding for output
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default="Results/runs.jsonl", help="Đường dẫn runs.jsonl")
    parser.add_argument("--results_dir", default="Results", help="Folder Results (để tìm CSV dự đoán)")
    parser.add_argument("--out", default="Plots", help="Folder output plots")
    args = parser.parse_args()

    ensure_dir(args.out)

    df = load_runs_jsonl(args.jsonl)
    agg = aggregate_models(df)

    # 4 plots
    plot_f1_heatmap(agg, args.out)
    plot_auc_heatmap(agg, args.out)
    plot_top5_f1_bar(agg, args.out)
    plot_best_model_confusion_matrix(agg, args.results_dir, args.out)

    print("\nHOÀN TẤT: Tất cả biểu đồ đã được lưu trong:", args.out)

if __name__ == "__main__":
    main()
