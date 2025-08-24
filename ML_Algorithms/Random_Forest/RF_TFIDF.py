import numpy as np
import Utility.utils as utils
from sklearn.ensemble import RandomForestClassifier


def train_eval_model(X_train, X_test, y_train, y_test, seed):
    # Chuẩn hoá nhãn 0/1
    y_train = np.asarray(y_train).astype(int)
    y_test  = np.asarray(y_test).astype(int)

    # Model
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Dự đoán
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]  # P(class=1)

    # Lưu theo cơ chế sẵn có của repo
    utils.save_results(y_test=y_test, y_pred=y_pred, y_prob=y_prob, file_name="RF_TFIDF")
    utils.save_probas(y_test=y_test, y_prob=y_prob, file_name="RF_TFIDF")
    utils.print_pretty_results(index_start=-1, file_name="RF_TFIDF")

    # Trả về metrics để main.py ghi JSONL
    metrics = utils.compute_metrics(y_true=y_test, y_pred=y_pred, y_prob=y_prob)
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
        seed=seed,
    )
    return metrics


def run(dataset, seed):
    file_path = f"Datasets/{dataset}_Balanced"
    code_data = utils.load_data(file_path=file_path)
    metrics = run_on_problems(code_data=code_data, seed=seed)
    return metrics
