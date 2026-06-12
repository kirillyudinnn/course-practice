import logging
from datetime import datetime

from omegaconf import DictConfig, OmegaConf

from src.models.beeformer.configs.schemas import BeeformerDataConfig
from src.utils.hdfs_file_manager import quick_load
from src.utils.spark import drop_table, open_spark, safe_insert_into, sf
from src.utils.utils import get_interactions, get_run_id

logger = logging.getLogger(__name__)


def main(conf: DictConfig) -> None:
    """
    Загружает интеракции из raw_interactions в подготовленную таблицу BeeFormer.
    """
    run_id = get_run_id()
    spark_conf = OmegaConf.to_object(conf.spark)

    with open_spark(spark_conf) as spark:
        data_config = BeeformerDataConfig.from_dict(
            quick_load(spark, conf.beeformer.configs.data_config),
        )
        filtered_items = spark.table(conf.beeformer.filtered_items)
        interactions_table_name = conf.beeformer.interactions

        interactions_last_date = datetime.strptime(
            data_config.interactions_last_date,
            "%Y-%m-%d",
        ).date()

        interactions = get_interactions(
            interaction_last_date=interactions_last_date,
            n_days=data_config.interaction_period_days,
            interaction_table_name=data_config.raw_interactions_table,
            allowed_event_types=data_config.event_types,
            user_id_col=data_config.user_id_col,
            item_id_col=data_config.item_id_col,
            event_col=data_config.event_col,
            spark=spark,
            drop_duplicates=True,
            duplicates_subset=["business_dt", "user_id", "item_id"],
        )

        logger.info(
            "Filter interactions by min user count: %s and min item count: %s",
            data_config.min_uc,
            data_config.min_ic,
        )

        interactions = interactions.dropna()
        interactions = interactions.join(filtered_items, on="item_id", how="inner")

        if data_config.min_ic > 0:
            item_count = (
                interactions.groupby("item_id")
                .agg(sf.count("user_id").alias("_user_count"))
                .filter(sf.col("_user_count") >= data_config.min_ic)
            )
            interactions = interactions.join(
                item_count.select("item_id"),
                on="item_id",
                how="inner",
            )

        if data_config.min_uc > 0:
            user_count = (
                interactions.groupby("user_id")
                .agg(sf.count("item_id").alias("_item_count"))
                .filter(sf.col("_item_count") >= data_config.min_uc)
            )
            interactions = interactions.join(
                user_count.select("user_id"),
                on="user_id",
                how="inner",
            )

        drop_table(spark, interactions_table_name)
        safe_insert_into(
            spark=spark,
            sdf=interactions,
            table=interactions_table_name,
            run_id=run_id,
        )
