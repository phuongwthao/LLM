import numpy as np
import Utility.utils as utils


def _doc_vector_fasttext(tokens, ft_model, vector_size):
    """Trả về 1 vector/doc bằng trung bình các token-vector có trong vocab."""
    vecs = [ft_model.wv[t] for t in tokens if t in ft_model.wv]
    if not vecs:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0, dtype=np.float32)


def train_eval_model(X_train, X_test, y_train, y_test, input_dim):
    # Chuẩn hoá nhãn về 0/1
    y_train = np.asarray(y_train).astype(int)
    y_test  = np.asarray(y_test).astype(int)

    # Build & fit theo utils để giữ hành vi cũ
    DNN = utils._build_DNN(input_dim=input_dim)
    utils._fit_model(
        model=DNN,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    # Dự đoán xác suất P(class=1) an toàn cho cả (N,1) hoặc (N,2)
    y_prob_raw = DNN.predict(X_test, batch_size=1024, verbose=0)
    if y_prob_raw.ndim == 2 and y_prob_raw.shape[1] == 2:
        y_prob = y_prob_raw[:, 1]
    else:
        y_prob = y_prob_raw.reshape(-1)

    # Dự đoán nhãn
    y_pred = (y_prob >= 0.5).astype(int)

    # Lưu theo cơ chế sẵn có của repo
    utils.save_results(y_test=y_test, y_pred=y_pred, y_prob=y_prob, file_name="DNN_FastText")
    utils.save_probas(y_test=y_test, y_prob=y_prob, file_name="DNN_FastText")
    utils.print_pretty_results(index_start=-1, file_name="DNN_FastText")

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
        input_dim=vector_size,
    )
    return metrics


def run(dataset, seed):
    file_path = f"Datasets/{dataset}_Balanced"
    code_data = utils.load_data(file_path=file_path)
    metrics = run_on_problems(code_data=code_data, seed=seed)
    return metrics

