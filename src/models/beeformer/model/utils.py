from dataclasses import asdict
import os
from typing import Any

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------

def sample_items(
    X_batch: torch.Tensor,
    n_items: int,
    m: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Select *m* items for the current training step.

    From the paper (Section 3):
        Let I_b be the set of items present in the current user batch.
        If |I_b| < m, add (m - |I_b|) items sampled uniformly at random from
        the rest of the catalogue, filling their X columns with zeros.
        If |I_b| >= m, subsample m items from I_b.

    The caller is responsible for zeroing the X columns of negative items;
    when X_sub is built via ``X_batch[:, selected_idx]`` those columns are
    already zero for purely negative items.

    Args:
        X_batch:  interaction matrix for the current user batch,
                  shape (batch_users, n_items).  Must reside on *device*.
        n_items:  total catalogue size (= X_batch.shape[1])
        m:        target number of items per step; clamped to n_items
        device:   torch device

    Returns:
        selected_idx: 1-D tensor of item indices, shape (min(m, n_items),)
    """
    m = min(m, n_items)

    # Items that have at least one interaction in the current user batch
    interacted_idx = (X_batch.sum(dim=0) > 0).nonzero(as_tuple=True)[0]
    n_interacted = interacted_idx.shape[0]

    if n_interacted >= m:
        # More interacted items than budget → subsample
        perm = torch.randperm(n_interacted, device=device)[:m]
        return interacted_idx[perm]

    # Fewer interacted items than budget → pad with random negatives
    n_neg = m - n_interacted

    all_idx = torch.arange(n_items, device=device)
    non_interacted_idx = all_idx[(X_batch.sum(dim=0) == 0)]

    # n_neg <= n_items - n_interacted is guaranteed when m <= n_items
    perm = torch.randperm(non_interacted_idx.shape[0], device=device)[:n_neg]
    negative_idx = non_interacted_idx[perm]

    return torch.cat([interacted_idx, negative_idx])


def leave_one_out_split(
    df: pd.DataFrame,
    user_col: str,
    item_col: str,
    seed: int = 101,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []

    for _, user_df in df.groupby(user_col):
        if len(user_df) <= 1:
            train_parts.append(user_df)
            continue

        val_idx = rng.choice(user_df.index, size=1)[0]
        val_parts.append(user_df.loc[[val_idx]])
        train_parts.append(user_df.drop(val_idx))

    return _concat_parts(train_parts), _concat_parts(val_parts)


def global_time_split(
    df: pd.DataFrame,
    user_col: str,
    time_col: str = "business_dt",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if time_col not in df.columns:
        raise ValueError(f"Column {time_col} is required for global-time-split")

    sorted_df = df.sort_values([user_col, time_col])
    val_idx = sorted_df.groupby(user_col).tail(1).index
    user_counts = sorted_df[user_col].value_counts()
    val_idx = [
        idx
        for idx in val_idx
        if user_counts.loc[sorted_df.loc[idx, user_col]] > 1
    ]

    val_mask = df.index.isin(val_idx)
    return (
        df[~val_mask].reset_index(drop=True),
        df[val_mask].reset_index(drop=True),
    )


def _concat_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).reset_index(drop=True)


def split_one_item_for_validation(
    df: pd.DataFrame,
    strategy: str,
    user_col: str = "user_idx",
    item_col: str = "item_idx",
    time_col: str = "business_dt",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "leave-one-out":
        return leave_one_out_split(df, user_col=user_col, item_col=item_col)
    if strategy == "global-time-split":
        return global_time_split(df, user_col=user_col, time_col=time_col)
    raise ValueError(f"Unsupported split_strategy={strategy}")


def build_interaction_matrix(
    user2items: dict[int, np.ndarray],
    n_users: int,
    n_items: int,
) -> torch.Tensor:
    matrix = torch.zeros((n_users, n_items), dtype=torch.float32)
    for user_idx, item_ids in user2items.items():
        matrix[user_idx, item_ids] = 1.0
    return matrix


def build_item_texts(
    content_df: pd.DataFrame,
    item_id2idx: dict[Any, int],
) -> list[str]:
    content = (
        content_df[["item_id", "description"]]
        .dropna(subset=["item_id", "description"])
        .drop_duplicates("item_id")
    )
    item_id2description = dict(zip(content["item_id"], content["description"]))

    missing_items = [
        item_id
        for item_id in item_id2idx
        if item_id not in item_id2description
    ]
    if missing_items:
        raise ValueError(
            "Content table does not contain description for "
            f"{len(missing_items)} items"
        )

    idx2item_id = {idx: item_id for item_id, idx in item_id2idx.items()}
    return [
        str(item_id2description[idx2item_id[item_idx]])
        for item_idx in range(len(item_id2idx))
    ]


@torch.no_grad()
def encode_all_items(
    model,
    item_texts: list[str],
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    embeddings = []

    for start in range(0, len(item_texts), batch_size):
        tokenized = model.tokenize(item_texts[start: start + batch_size])
        embeddings.append(model(tokenized).detach())

    return torch.vstack(embeddings)


@torch.no_grad()
def get_recommendations(
    model,
    item_texts: list[str],
    user_id2items: dict[Any, np.ndarray],
    item_id2idx: dict[Any, int],
    top_k: int,
    item_encode_batch_size: int,
    device: torch.device,
    user_batch_size: int = 64,
) -> pd.DataFrame:
    idx2item_id = {idx: item_id for item_id, idx in item_id2idx.items()}

    A = encode_all_items(model, item_texts, item_encode_batch_size).to(device)
    n_items = len(item_id2idx)
    user_ids = list(user_id2items.keys())
    results = []

    for start in range(0, len(user_ids), user_batch_size):
        batch_user_ids = user_ids[start: start + user_batch_size]
        X_batch = torch.zeros(
            (len(batch_user_ids), n_items),
            dtype=torch.float32,
            device=device,
        )

        for row_idx, user_id in enumerate(batch_user_ids):
            X_batch[row_idx, user_id2items[user_id]] = 1.0

        scores = X_batch @ A @ A.T - X_batch
        scores[X_batch > 0] = -torch.inf
        _, top_indices = torch.topk(scores, k=top_k, dim=1)

        for user_id, rec_indices in zip(batch_user_ids, top_indices):
            rec_items = [idx2item_id[item_idx.item()] for item_idx in rec_indices]
            results.append((user_id, rec_items))

    return pd.DataFrame(results, columns=["user_id", "recs"])


def get_user_idx_recommendations(
    model,
    item_texts: list[str],
    user_idx2items: dict[int, np.ndarray],
    n_items: int,
    top_k: int,
    item_encode_batch_size: int,
    device: torch.device,
    user_batch_size: int = 64,
) -> dict[int, list[int]]:
    item_id2idx = {idx: idx for idx in range(n_items)}
    return (
        get_recommendations(
            model=model,
            item_texts=item_texts,
            user_id2items=user_idx2items,
            item_id2idx=item_id2idx,
            top_k=top_k,
            item_encode_batch_size=item_encode_batch_size,
            device=device,
            user_batch_size=user_batch_size,
        )
        .set_index("user_id")["recs"]
        .to_dict()
    )


def save_checkpoint(
    model,
    config,
    item_id2idx: dict[Any, int],
    checkpoint_path: str,
) -> None:
    save_dir = os.path.dirname(checkpoint_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": asdict(config.model),
            "training_config": asdict(config.training),
            "item_id2idx": item_id2idx,
        },
        checkpoint_path,
    )
