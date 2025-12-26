import os
import sys
import json
import argparse
from datetime import datetime

# Mapping các tổ hợp embedding/algorithm hợp lệ
SUPPORTED = {
    "TFIDF": {"DNN", "RF", "LR", "DT", "XGB", "GMM"},
    "Word2Vec": {"DNN", "RF", "LR", "DT", "XGB", "GMM"},
    "FastText": {"DNN", "RF", "LR", "DT", "XGB", "GMM"},
    "SBERT": {"DNN", "RF", "LR", "DT", "XGB", "GMM"},
}
# Nhóm không phụ thuộc embedding
NO_EMBED_ALGOS = {"features", "bayes"}

RUNS_JSONL = os.path.join("Results", "runs.jsonl")


# ========================= Helpers =========================
def check_experiment_preconditions():
    os.makedirs("Results", exist_ok=True)
    os.makedirs("Datasets", exist_ok=True)
    if not os.listdir("Datasets"):
        print(
            "No dataset found in ./Datasets.\n"
            "- Download examples:\n"
            "  Unformatted: https://th-koeln.sciebo.de/s/XZRR45yzO0rRuj3\n"
            "  Embedded:    https://th-koeln.sciebo.de/s/5kh6qOhEcO5ueFV\n"
            "Place the unzipped .jsonl in the Datasets folder.\n"
            "Repo experiments often refer to: Unformatted_Balanced_Embedded.jsonl"
        )
        sys.exit(1)


def _now_time_str():
    # YYYY-mm-dd HH:MM:SS
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _pick_core_metrics(metrics: dict):
    """
    Chỉ giữ 4 metric chính: accuracy, precision, recall, auc (lower-case).
    Bỏ qua key khác cho gọn file; nếu thiếu thì không thêm.
    """
    if not isinstance(metrics, dict):
        return {}
    lower = {str(k).lower(): v for k, v in metrics.items()}
    out = {}
    for k in ("accuracy", "precision", "recall", "auc"):
        v = lower.get(k)
        if isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def save_result(*, dataset, embedding, algorithm, seed, metrics):
    """
    Ghi đúng 1 file JSONL duy nhất: Results/runs.jsonl
    Mỗi dòng = 1 JSON object: {time, dataset, embedding, algorithm, seed, metrics:{...}}
    """
    os.makedirs("Results", exist_ok=True)

    row = {
        "time": _now_time_str(),
        "dataset": dataset,
        "embedding": embedding,
        "algorithm": algorithm,
        "seed": int(seed),
        "metrics": _pick_core_metrics(metrics or {}),
    }

    with open(RUNS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"↳ Appended to {RUNS_JSONL}: {row}")


# ========================= Runners =========================
def run_no_embed(dataset: str, algorithm: str, seed: int):
    if algorithm == "features":
        from ML_Algorithms.Feature_Based.feature_algorithms import run
        print(f"Bắt đầu train (no-embed: {algorithm})...")
        return run(dataset=dataset, seed=seed)
    elif algorithm == "bayes":
        from Bayes_Classifier.bayes_class import run
        print(f"Bắt đầu train (no-embed: {algorithm})...")
        return run(dataset=dataset, seed=seed)
    else:
        raise ValueError(f"Unexpected no-embed algorithm: {algorithm}")


def import_module_for(embedding: str, algorithm: str):
    if embedding not in SUPPORTED or algorithm not in SUPPORTED[embedding]:
        raise ValueError(
            f"Unsupported combination: embedding={embedding}, algorithm={algorithm}. "
            f"Supported: {SUPPORTED} | no-embed={NO_EMBED_ALGOS}"
        )

    if embedding == "TFIDF":
        if algorithm == "DNN":
            from ML_Algorithms.Deep_Neural_Network import DNN_TFIDF as mod
        elif algorithm == "RF":
            from ML_Algorithms.Random_Forest import RF_TFIDF as mod
        elif algorithm == "LR":
            from ML_Algorithms.Logistic_Regression import LR_TFIDF as mod
        elif algorithm == "DT":
            from ML_Algorithms.Decision_Tree import DT_TFIDF as mod
        elif algorithm == "XGB":
            from ML_Algorithms.eXtreme_Gradient_Boosting import XGB_TFIDF as mod
        elif algorithm == "OPCT":
            from ML_Algorithms.Oblique_Predictive_Clustering_Tree import OPCT_TFIDF as mod
        elif algorithm == "GMM":
            from ML_Algorithms.Gaussian_Mixture_Model import GMM_TFIDF as mod
        return mod

    if embedding == "Word2Vec":
        if algorithm == "DNN":
            from ML_Algorithms.Deep_Neural_Network import DNN_Word2Vec as mod
        elif algorithm == "RF":
            from ML_Algorithms.Random_Forest import RF_Word2Vec as mod
        elif algorithm == "LR":
            from ML_Algorithms.Logistic_Regression import LR_Word2Vec as mod
        elif algorithm == "DT":
            from ML_Algorithms.Decision_Tree import DT_Word2Vec as mod
        elif algorithm == "XGB":
            from ML_Algorithms.eXtreme_Gradient_Boosting import XGB_Word2Vec as mod
        elif algorithm == "GMM":
            from ML_Algorithms.Gaussian_Mixture_Model import GMM_Word2Vec as mod
        return mod

    if embedding == "FastText":
        if algorithm == "DNN":
            from ML_Algorithms.Deep_Neural_Network import DNN_FastText as mod
        elif algorithm == "RF":
            from ML_Algorithms.Random_Forest import RF_FastText as mod
        elif algorithm == "LR":
            from ML_Algorithms.Logistic_Regression import LR_FastText as mod
        elif algorithm == "DT":
            from ML_Algorithms.Decision_Tree import DT_FastText as mod
        elif algorithm == "XGB":
            from ML_Algorithms.eXtreme_Gradient_Boosting import XGB_FastText as mod
        elif algorithm == "GMM":
            from ML_Algorithms.Gaussian_Mixture_Model import GMM_FastText as mod
        return mod

    if embedding == "SBERT":
        if algorithm == "DNN":
            from ML_Algorithms.Deep_Neural_Network import DNN_SBERT as mod
        elif algorithm == "RF":
            from ML_Algorithms.Random_Forest import RF_SBERT as mod
        elif algorithm == "LR":
            from ML_Algorithms.Logistic_Regression import LR_SBERT as mod
        elif algorithm == "DT":
            from ML_Algorithms.Decision_Tree import DT_SBERT as mod
        elif algorithm == "XGB":
            from ML_Algorithms.eXtreme_Gradient_Boosting import XGB_SBERT as mod
        elif algorithm == "GMM":
            from ML_Algorithms.Gaussian_Mixture_Model import GMM_SBERT as mod
        return mod

    raise AssertionError("Unhandled embedding mapping.")


def parse_by(pairs):
    """
    Parse --by kiểu: TFIDF=RF,LR Word2Vec=DNN,GMM  -> {"TFIDF": {"RF","LR"}, "Word2Vec":{"DNN","GMM"}}
    """
    mapping = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Invalid --by item (expect EMB=ALG1,ALG2): {item}")
        emb, algs = item.split("=", 1)
        emb = emb.strip()
        algs_set = {a.strip() for a in algs.split(",") if a.strip()}
        mapping[emb] = algs_set
    return mapping


# ========================= Main =========================
def main():
    check_experiment_preconditions()

    parser = argparse.ArgumentParser(description="Run the ML algorithms on the dataset")
    parser.add_argument(
        "--dataset",
        choices=["Formatted", "Unformatted"],
        default="Unformatted",
        help="Dataset selector (affects which .jsonl is loaded inside modules).",
    )
    # Cho phép nhiều embedding
    parser.add_argument(
        "--embedding",
        nargs="+",
        choices=["TFIDF", "Word2Vec", "FastText", "SBERT"],
        default=["TFIDF"],
        help="One or more embeddings to run.",
    )
    # Cho phép nhiều thuật toán (áp dụng chung cho mọi embedding nếu không dùng --by)
    parser.add_argument(
        "--algorithm",
        nargs="*",
        choices=["bayes", "DNN", "DT", "features", "GMM", "LR", "OPCT", "RF", "XGB"],
        default=None,
        help="Algorithms to run for ALL selected embeddings (filtered by compatibility). "
             "If omitted and --by not provided, will run ALL supported algorithms for each embedding.",
    )
    # Group thuật toán theo từng embedding
    parser.add_argument(
        "--by",
        nargs="*",
        help='Optional per-embedding groups. Example: --by TFIDF=RF,LR Word2Vec=DNN,GMM',
    )
    # Thuật toán không cần embedding
    parser.add_argument(
        "--no-embed",
        nargs="*",
        choices=sorted(NO_EMBED_ALGOS),
        default=None,
        help="Algorithms that do not require embedding (e.g., features, bayes).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    try:
        # 1) Xử lý no-embed trước (features/bayes)
        if args.no_embed:
            for algo in args.no_embed:
                print(f"\n=== Run: dataset={args.dataset}, no-embed={algo}, seed={args.seed} ===")
                metrics = run_no_embed(args.dataset, algo, args.seed)
                save_result(
                    dataset=args.dataset,
                    embedding="NO_EMBED",
                    algorithm=algo,
                    seed=args.seed,
                    metrics=metrics,
                )

        # 2) Tạo plan chạy cho từng embedding
        by_map = parse_by(args.by)

        for emb in args.embedding:
            if by_map and emb in by_map:
                algos = by_map[emb]
            elif args.algorithm:
                algos = set(args.algorithm) & SUPPORTED[emb]
            else:
                algos = SUPPORTED[emb]

            if not algos:
                raise ValueError(
                    f"No valid algorithms for embedding={emb}. "
                    f"Requested: {set(args.algorithm) if args.algorithm else 'None'}. "
                    f"Supported: {SUPPORTED[emb]}"
                )

            for algo in sorted(algos):
                mod = import_module_for(emb, algo)
                print(
                    f"\n=== Run: dataset={args.dataset}, embedding={emb}, algorithm={algo}, seed={args.seed} ==="
                )
                metrics = mod.run(dataset=args.dataset, seed=args.seed)  # nên trả về dict
                save_result(
                    dataset=args.dataset,
                    embedding=emb,
                    algorithm=algo,
                    seed=args.seed,
                    metrics=metrics,
                )

        print("\nHoàn tất tất cả cấu hình.")

    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
