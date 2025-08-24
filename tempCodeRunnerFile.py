import os
import sys
import argparse

# Mapping các tổ hợp embedding/algorithm hợp lệ
SUPPORTED = {
    "TFIDF": {"DNN", "RF", "LR", "DT", "XGB", "OPCT", "GMM"},
    "Word2Vec": {"DNN", "GMM"},
}
# Nhóm không phụ thuộc embedding
NO_EMBED_ALGOS = {"features", "bayes"}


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
        elif algorithm == "GMM":
            from ML_Algorithms.Gaussian_Mixture_Model import GMM_Word2Vec as mod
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
        choices=["TFIDF", "Word2Vec"],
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

    # Xử lý no-embed trước (features/bayes)
    if args["no_embed"] if isinstance(args, dict) else args.no_embed:
        for algo in args.no_embed:
            run_no_embed(args.dataset, algo, args.seed)

    # Tạo plan chạy cho từng embedding
    by_map = parse_by(args.by)
    try:
        for emb in args.embedding:
            if by_map and emb in by_map:
                # Nếu user chỉ định nhóm cho embedding này
                algos = by_map[emb]
            elif args.algorithm:
                # Dùng danh sách thuật toán chung, lọc theo tương thích
                algos = set(args.algorithm) & SUPPORTED[emb]
            else:
                # Mặc định: chạy tất cả thuật toán hợp lệ cho embedding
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
                mod.run(dataset=args.dataset, seed=args.seed)
        print("\nHoàn tất tất cả cấu hình.")

    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
