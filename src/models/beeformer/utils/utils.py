from typing import Any, Dict, List, Tuple

from clearml import StorageManager
import numpy as np
import pandas as pd


def precision_at_k(recommendations, y_true, k_items: int, k=None):
    precisions = []

    if k is not None:
        truncated_recommendations = {
            user_id: recs[:k]
            for user_id, recs in recommendations.items()
        }
        k_items = k
    else:
        truncated_recommendations = recommendations

    for user, recs in truncated_recommendations.items():
        if user not in y_true:
            continue

        true_items = set(y_true[user])
        if not true_items:
            continue

        hits = len(set(recs) & true_items)
        precisions.append(hits / k_items)

    return float(np.mean(precisions))


def recall_at_k(recommendations, y_true, k_items: int, k=None):
    recalls = []

    if k is not None:
        truncated_recommendations = {
            user_id: recs[:k]
            for user_id, recs in recommendations.items()
        }
        k_items = k
    else:
        truncated_recommendations = recommendations

    for user, recs in truncated_recommendations.items():
        if user not in y_true:
            continue

        true_items = set(y_true[user])
        if not true_items:
            continue

        hits = len(set(recs) & true_items)
        recalls.append(hits / len(true_items))

    return float(np.mean(recalls))


def ndcg_at_k(recommendations, y_true, k_items: int, k=None):
    ndcgs = []

    if k is not None:
        truncated_recommendations = {
            user_id: recs[:k]
            for user_id, recs in recommendations.items()
        }
        k_items = k
    else:
        truncated_recommendations = recommendations

    for user, recs in truncated_recommendations.items():
        if user not in y_true:
            continue

        true_items = set(y_true[user])
        if not true_items:
            continue

        dcg = 0.0
        for idx, item in enumerate(recs):
            if item in true_items:
                dcg += 1.0 / np.log2(idx + 2)

        ideal_hits = min(len(true_items), k_items)
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


def coverage_at_k(recommendations, n_items):
    unique_items = set()
    for item_list in recommendations.values():
        unique_items.update(item_list)
    return len(unique_items) / n_items


def calc_val_metrics(
    recommendations: Dict[int, List],
    y_true: Dict[int, List],
    rec_k_items: int,
    n_items: int,
    k: int = None,
):
    k_ = rec_k_items or k
    return {
        f"precision@{k_}": precision_at_k(recommendations, y_true, rec_k_items, k),
        f"recall@{k_}": recall_at_k(recommendations, y_true, rec_k_items, k),
        f"ndcg@{k_}": ndcg_at_k(recommendations, y_true, rec_k_items, k),
        f"coverage@{k_}": coverage_at_k(recommendations, n_items),
    }


def encode_users_items(
    df: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> Tuple[pd.DataFrame, Dict, Dict]:
    user_ids = df[user_col].unique()
    item_ids = df[item_col].unique()

    user_id2idx = {uid: idx for idx, uid in enumerate(user_ids)}
    item_id2idx = {iid: idx for idx, iid in enumerate(item_ids)}

    df = df.copy()
    df["user_idx"] = df[user_col].map(user_id2idx)
    df["item_idx"] = df[item_col].map(item_id2idx)

    return df, user_id2idx, item_id2idx


def build_user_item_dict(
    df: pd.DataFrame,
    user_col: str = "user_idx",
    item_col: str = "item_idx",
) -> dict[int, np.ndarray]:
    return (
        df.groupby(user_col)[item_col]
        .apply(lambda values: np.array(values.values, dtype=np.int64))
        .to_dict()
    )


def load_dataframe_from_s3(
    s3_directory: str,
    file_format: str = ".parquet",
) -> pd.DataFrame:
    if not s3_directory.endswith("/"):
        s3_directory = s3_directory + "/"

    if file_format not in (".csv", ".parquet"):
        raise RuntimeError(f"Not allowed file format: {file_format}")

    objects: List[str] = StorageManager.list(
        remote_url=s3_directory,
        return_full_path=True,
    )

    file_urls = []
    for obj in objects:
        if obj.endswith("_SUCCESS"):
            continue
        if obj.endswith(file_format):
            file_urls.append(obj)

    if not file_urls:
        raise RuntimeError(f"No {file_format} files found in {s3_directory}")

    dfs = []
    for url in file_urls:
        local_path = StorageManager.get_local_copy(url)
        if file_format == ".csv":
            df = pd.read_csv(local_path)
        elif file_format == ".parquet":
            df = pd.read_parquet(local_path)
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def get_top_items(
    train_interactions: pd.DataFrame,
    top_k: int,
    item_colname: str,
) -> List[int | str]:
    return train_interactions[item_colname].value_counts().head(top_k).index.tolist()
