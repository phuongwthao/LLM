import spyct
import numpy as np
import Utility.utils as utils
from keras.utils import to_categorical


def train_eval_model(X_train, X_test, y_train, y_test):
    # Chuẩn hoá nhãn về 0/1 (nhỡ có dtype bool)
    y_train = np.asarray(y_train).astype(int)
    y_test  = np.asarray(y_test).astype(int)

    n_opcts = 10
    best_score_mean = -np.inf
    best_prob = None
    best_opct = None

    # Khởi tạo nhiều mô hình OPCT, chọn mô hình tốt nhất trên tập test (như code gốc)
    opcts = [spyct.Model(num_trees=1) for _ in range(n_opcts)]
    y_train_cat = to_categorical(y_train, num_classes=2)

    for i in range(n_opcts):
        opcts[i].fit(X_train, y_train_cat)
        proba = opcts[i].predict(X_test)              # shape (N, 2)
        y_pred_i = np.argmax(proba, axis=1)
        y_prob_i = proba[:, 1]

        # _evaluate_model trả về vector metric; lấy trung bình như code gốc
        score_mean = np.mean(utils._evaluate_model(y_test=y_test, y_pred=y_pred_i, y_prob=y_prob_i))
        if score_mean > best_score_mean:
            best_score_mean = score_mean
            best_prob = y_prob_i
            best_opct = opcts[i]

    # Phòng trường hợp best_opct vẫn None (rất hiếm): dùng mô hình đầu tiên
    if best_opct is None:
        best_opct = opcts[0]
        proba = best_opct.predict(X_test)
        best_prob = proba[:, 1]

    y_pred = np.argmax(best_opct.predict(X_test), axis=1)

    # Lưu theo cơ chế sẵn có của repo
    utils.save_results(y_test=y_test, y_pred=y_pred, y_prob=best_prob, file_name="OPCT_TFIDF")
    utils.save_probas(y_test=y_test, y_prob=best_prob, file_name="OPCT_TFIDF")
    utils.print_pretty_results(index_start=-1, file_name="OPCT_TFIDF")

    # Trả về metrics cho main.py ghi JSONL
    metrics = utils.compute_metrics(y_true=y_test, y_pred=y_pred, y_prob=best_prob)
    return metrics


def run_on_problems(code_data, seed):
    # Split theo problems
    X_train_df, X_test_df = utils._split_on_problems(X=code_data, seed=seed, test_size=0.2)

    y_train = X_train_df["label"].values
    y_test  = X_test_df["label"].values

    # TFIDF train
    X_train, embedder = utils._tfidf(corpus=X_train_df["code"].values, max_features=1536)

    # TFIDF test (tokenize rồi transform)
    X_test = embedder.transform(utils._tokenize(corpus=X_test_df["code"].values)).toarray()

    metrics = train_eval_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
    return metrics


def run(dataset, seed):
    file_path = f"Datasets/{dataset}_Balanced"
    code_data = utils.load_data(file_path=file_path)
    metrics = run_on_problems(code_data=code_data, seed=seed)
    return metrics
