import numpy as np
import Utility.utils as utils
from sklearn.linear_model import LogisticRegression


def train_eval_model(X_train, X_test, y_train, y_test, seed):
    # Chuẩn hoá nhãn 0/1
    y_train = np.asarray(y_train).astype(int)
    y_test  = np.asarray(y_test).astype(int)

    # Model: dùng liblinear ổn định cho binary, có predict_proba
    LR = LogisticRegression(
        solver="liblinear",
        random_state=seed,
        max_iter=2000,
        n_jobs=None,  # không hỗ trợ n_jobs cho liblinear
    )
    LR.fit(X_train, y_train)

    # Dự đoán
    y_pred = LR.predict(X_test)
    y_prob = LR.predict_proba(X_test)[:, 1]  # P(class=1)

    # Lưu theo cơ chế sẵn có của repo
    utils.save_results(y_test=y_test, y_pred=y_pred, y_prob=y_prob, file_name="LR_SBERT")
    utils.save_probas(y_test=y_test, y_prob=y_prob, file_name="LR_SBERT")
    utils.print_pretty_results(index_start=-1, file_name="LR_SBERT")

    # Trả về metrics để main.py ghi JSONL
    metrics = utils.compute_metrics(y_true=y_test, y_pred=y_pred, y_prob=y_prob)
    return metrics


def run_on_problems(code_data, seed):
    # Split theo problems
    X_train_df, X_test_df = utils._split_on_problems(X=code_data, seed=seed, test_size=0.2)

    y_train = X_train_df["label"].values
    y_test  = X_test_df["label"].values
    train_texts = X_train_df["code"].values
    test_texts = X_test_df["code"].values

    # SBERT embeddings
    X_train, _ = utils._sbert(train_texts)
    X_test, _ = utils._sbert(test_texts)

    metrics = train_eval_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        seed=seed,
    )
    return metrics


def run(dataset, seed):
    file_path = f"Datasets/{dataset}_Balanced"
    code_data = utils.load_data(file_path=file_path)
    metrics = run_on_problems(code_data=code_data, seed=seed)
    return metrics

