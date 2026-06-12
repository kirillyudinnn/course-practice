from clearml import StorageManager, Task
from structlog import get_logger
import torch

from configs.schemas import BeeformerModelConfig
from model.model import BeeFormerEncoder
from model.trainer import Trainer
from model.utils import (
    build_interaction_matrix,
    build_item_texts,
    get_recommendations,
    split_one_item_for_validation,
)
from utils.utils import (
    build_user_item_dict,
    calc_val_metrics,
    encode_users_items,
    get_top_items,
    load_dataframe_from_s3,
)


def main() -> None:
    task = Task.init()
    logger = get_logger()

    logger.info("Start BeeFormer training")

    params = task.get_configuration_object_as_dict(name="params")
    s3_interactions_path = params["s3_interactions_path"]
    s3_content_path = params["s3_content_path"]
    s3_recommendations_path = params["s3_recommendations_path"]

    config = BeeformerModelConfig.from_dict(params["model_config"])
    device = torch.device(config.training.device)

    logger.info("Load interactions from S3")
    interactions = load_dataframe_from_s3(
        s3_directory=s3_interactions_path,
        file_format=".parquet",
    )
    logger.info("Load content from S3")
    content = load_dataframe_from_s3(
        s3_directory=s3_content_path,
        file_format=".parquet",
    )

    content["item_id"] = content["item_id"].astype(interactions["item_id"].dtype)
    content_item_ids = set(content["item_id"].dropna().unique())
    interaction_item_ids = set(interactions["item_id"].dropna().unique())
    item_ids_without_description = interaction_item_ids - content_item_ids
    logger.info(
        "Items from interactions without description in content: %s",
        len(item_ids_without_description),
    )
    if item_ids_without_description:
        interactions = interactions[
            ~interactions["item_id"].isin(item_ids_without_description)
        ].reset_index(drop=True)

    user_interaction_counts = interactions.groupby("user_id").size()
    users_with_few_interactions = user_interaction_counts[
        user_interaction_counts < 3
    ].index
    logger.info(
        "Users with fewer than 3 interactions: %s",
        len(users_with_few_interactions),
    )
    if len(users_with_few_interactions) > 0:
        interactions = interactions[
            ~interactions["user_id"].isin(users_with_few_interactions)
        ].reset_index(drop=True)

    n_items = interactions["item_id"].nunique()
    n_users = interactions["user_id"].nunique()
    logger.info(f"Number of users: {n_users}")
    logger.info(f"Number of items: {n_items}")

    logger.info("Encode user and item identifiers")
    interactions, user_id2idx, item_id2idx = encode_users_items(
        df=interactions,
        user_col="user_id",
        item_col="item_id",
    )
    item_texts = build_item_texts(content, item_id2idx)

    logger.info(f"Split validation by strategy={config.training.split_strategy}")
    train_df, val_df = split_one_item_for_validation(
        df=interactions,
        strategy=config.training.split_strategy,
        user_col="user_idx",
        item_col="item_idx",
        time_col="business_dt",
    )
    if val_df.empty:
        raise ValueError(
            "Validation split is empty. BeeFormer requires users with at "
            "least two interactions to hold out one item."
        )

    train_user2items = build_user_item_dict(
        train_df,
        user_col="user_idx",
        item_col="item_idx",
    )
    val_user2items = build_user_item_dict(
        val_df,
        user_col="user_idx",
        item_col="item_idx",
    )

    logger.info(f"Count top {config.training.top_k} items for baseline")
    top_items = get_top_items(train_df, config.training.top_k, "item_idx")
    baseline_metrics = calc_val_metrics(
        recommendations={user: top_items for user in val_user2items.keys()},
        y_true=val_user2items,
        rec_k_items=config.training.top_k,
        n_items=n_items,
    )

    train_matrix = build_interaction_matrix(
        user2items=train_user2items,
        n_users=len(user_id2idx),
        n_items=len(item_id2idx),
    )

    logger.info("Create model")
    model = BeeFormerEncoder(
        model_name_hg=config.model.model_name_hg,
        device=device,
        trainable_last_n_layers=config.model.trainable_last_n_layers,
        pooling_method=config.model.pooling_method,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.training.learning_rate,
    )
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    logger.info(f"Trainable: {trainable:,}")
    logger.info(f"Total: {total:,}")
    logger.info(f"Ratio: {trainable/total:.2%}")

    trainer = Trainer(
        model=model,
        item_texts=item_texts,
        optimizer=optimizer,
        user_batch_size=config.training.batch_size,
        m=config.training.m,
        item_encode_batch_size=config.training.item_encode_batch_size,
        device=device,
        logger=task.get_logger(),
    )

    logger.info("Start training")
    best_epoch = trainer.fit(
        train_matrix=train_matrix,
        train_user2items=train_user2items,
        val_user2items=val_user2items,
        baseline_metrics=baseline_metrics,
        config=config,
        item_id2idx=item_id2idx,
    )
    logger.info(f"Best epoch: {best_epoch}")

    logger.info("Offline inference")
    all_user2items = build_user_item_dict(
        interactions,
        user_col="user_id",
        item_col="item_idx",
    )

    offline_recommendations = get_recommendations(
        model=model,
        item_texts=item_texts,
        user_id2items=all_user2items,
        item_id2idx=item_id2idx,
        top_k=config.n_candidates,
        item_encode_batch_size=config.training.item_encode_batch_size,
        device=device,
        user_batch_size=config.training.batch_size,
    )

    logger.info("Write offline recommendations as parquet file")
    temporary_path = "./offline_recommendations.parquet"
    offline_recommendations.to_parquet(path=temporary_path, index=False)

    logger.info("Upload recommendations to S3")
    StorageManager.upload_file(
        local_file=temporary_path,
        remote_url=s3_recommendations_path,
    )

    logger.info("Done!")


if __name__ == "__main__":
    main()
