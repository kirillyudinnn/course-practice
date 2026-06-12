import logging

from omegaconf import DictConfig, OmegaConf

from src.models.beeformer.configs.schemas import BeeformerDataConfig
from src.models.popular_candidates_by_category.utils import filter_allowed_items
from src.utils.hdfs_file_manager import quick_load
from src.utils.spark import StringType, drop_table, open_spark, safe_insert_into, sf
from src.utils.utils import get_run_id

logger = logging.getLogger(__name__)


def main(conf: DictConfig) -> None:
    """
    Фильтрует таблицу item_features на основе статических фильтров и записывает item_id.
    """
    run_id = get_run_id()
    item_col_value = "item_col_value"

    spark_conf = OmegaConf.to_object(conf.spark)

    with open_spark(spark_conf) as spark:
        filtered_items_table_name = conf.beeformer.filtered_items
        data_config = BeeformerDataConfig.from_dict(
            quick_load(spark, conf.beeformer.configs.data_config),
        )

        item_features = spark.table(data_config.raw_item_features_table)
        extra_filters = data_config.extra_filters

        if len(extra_filters) == 0:
            filtered_item_ids = item_features.select(sf.col(item_col_value).alias("item_id"))
        else:
            logger.info("Filtering item_features with %s filters", extra_filters)
            filtered_item_ids = filter_allowed_items(item_features, extra_filters, item_col_value)

        logger.info("Take DISTINCT(ITEM_ID) from item_features table")
        filtered_item_ids = filtered_item_ids.distinct()

        logger.info("Cast item_id to StringType")
        filtered_item_ids = filtered_item_ids.withColumn(
            "item_id",
            sf.col("item_id").cast(StringType()),
        )

        logger.info("Columns: %s", filtered_item_ids.columns)

        drop_table(spark, filtered_items_table_name)
        safe_insert_into(
            spark=spark,
            sdf=filtered_item_ids,
            table=filtered_items_table_name,
            run_id=run_id,
        )

    logger.info("Done!")
