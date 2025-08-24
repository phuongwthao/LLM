import os
import numpy as np
import Utility.utils as utils
from gensim.models import Word2Vec


# ==== Helpers: doc-embedding (mean pooling) ===================================
def _doc_vector(tokens, w2v, vector_size):
    """Trả về 1 vector/doc bằng trung bình các token-vector có trong vocab.
       Nếu doc không có token hợp lệ -> vector 0."""
    wv = w2v.wv
    vecs = [wv[t] for t in tokens if t in wv]
    if not vecs:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0, dtype=np.float32)


def _build_doc_matrix(token_lists, w2v, vector_size, batch=4096, dtype=np.float32):
    """Tạo ma trận (n_docs, vector_size) theo batch để tránh tốn RAM đột biến."""
    n = len(token_lists)
    X = np.zeros((n, vector_size), dtype=dtype)
    i = 0
    while i < n:
        j = min(i + batch, n)
        for k in range(i, j):
            X[k] = _doc_vector(token_lists[k], w2v, vector_size)
        i = j
    return X


# ==== Train & eval ============================================================
def train_eval_model(X_train, X_test, y_train, y_test, input_dim):
    """
    Huấn luyện DNN trên doc-embeddings và lưu kết quả theo util của repo.
    Đồng thời trả về metrics dict để main.py ghi CSV.
    """
    # Build & fit theo utils để giữ hành vi cũ
    DNN = utils._build_DNN(input_dim=input_dim)

    utils._fit_model(
        model=DNN,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,   # y_test doc-level (0/1)
    )

    # Xác suất dự đoán cho TEST (doc-level)
    y_prob_raw = DNN.predict(X_test, batch_size=1024, verbose=0)
    # Chuẩn hoá ra vector (N,) là P(class=1)
    if y_prob_raw.ndim == 2 and y_prob_raw.shape[1] == 2:
        y_prob = y_prob_raw[:, 1]
    else:
        y_prob = y_prob_raw.reshape(-1)

    # Nhãn 0/1
    y_test_bin = y_test.astype(int)
    y_pred = (y_prob >= 0.5).astype(int)

    # Lưu theo cơ chế sẵn có của repo (giữ nguyên hành vi in/ghi cũ)
    utils.save_results(y_test=y_test_bin, y_pred=y_pred, y_prob=y_prob, file_name="DNN_Word2Vec")
    utils.save_probas(y_test=y_test_bin, y_prob=y_prob, file_name="DNN_Word2Vec")
    utils.print_pretty_results(index_start=-1, file_name="DNN_Word2Vec")

    # Trả về metrics để main.py ghi CSV
    metrics = utils.compute_metrics(y_true=y_test_bin, y_pred=y_pred, y_prob=y_prob)
    return metrics


def run_on_problems(code_data, seed):
    # 1) Split theo problems
    X_train_com, X_test_com = utils._split_on_problems(
        X=code_data, seed=seed, test_size=0.2
    )

    # 2) Văn bản & nhãn (doc-level)
    y_train = X_train_com["label"].astype(int).values
    y_test  = X_test_com["label"].astype(int).values

    train_texts = X_train_com["code"].values
    test_texts  = X_test_com["code"].values

    # 3) Tokenize (dùng util sẵn có)
    train_tokens = utils._tokenize(corpus=train_texts)
    test_tokens  = utils._tokenize(corpus=test_texts)

    # 4) Train Word2Vec nhẹ cho doc-embeddings
    vector_size = 200
    window = 5
    min_count = 2
    epochs = 5
    workers = os.cpu_count() or 4

    # Một số phiên bản gensim không hỗ trợ tham số seed -> bọc try/except
    try:
        w2v = Word2Vec(
            sentences=train_tokens,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
            seed=seed,
        )
    except TypeError:
        w2v = Word2Vec(
            sentences=train_tokens,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
        )

    # 5) Tạo doc-embedding (mỗi doc -> 1 vector nhỏ)
    X_train = _build_doc_matrix(train_tokens, w2v, vector_size, dtype=np.float32)
    X_test  = _build_doc_matrix(test_tokens,  w2v, vector_size, dtype=np.float32)

    # 6) Train & eval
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
