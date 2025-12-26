import numpy as np
import Utility.utils as utils
from sklearn.linear_model import LogisticRegression


def _doc_vector_fasttext(tokens, ft_model, vector_size):
    """Trả về 1 vector/doc bằng trung bình các token-vector có trong vocab."""
    vecs = [ft_model.wv[t] for t in tokens if t in ft_model.wv]
    if not vecs:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0, dtype=np.float32)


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
    utils.save_results(y_test=y_test, y_pred=y_pred, y_prob=y_prob, file_name="LR_FastText")
    utils.save_probas(y_test=y_test, y_prob=y_prob, file_name="LR_FastText")
    utils.print_pretty_results(index_start=-1, file_name="LR_FastText")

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
    train_tokens = utils._tokenize(corpus=train_texts)
    test_tokens = utils._tokenize(corpus=test_texts)

    # FastText train
    vector_size = 200
    X_train, ft_model = utils._fasttext(train_texts, vector_size=vector_size, seed=seed)
    
    # FastText test
    X_test = np.array([_doc_vector_fasttext(tokens, ft_model, vector_size) for tokens in test_tokens])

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

