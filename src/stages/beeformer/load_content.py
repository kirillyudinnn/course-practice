import logging

from omegaconf import DictConfig, OmegaConf

from src.models.beeformer.configs.schemas import BeeformerDataConfig
from src.utils.hdfs_file_manager import quick_load
from src.utils.spark import StringType, drop_table, open_spark, safe_insert_into, sf
from src.utils.utils import get_run_id

logger = logging.getLogger(__name__)


def main(conf: DictConfig) -> None:
    """
    Готовит таблицу BeeFormer content с колонками item_id и description.
    """
    run_id = get_run_id()
    spark_conf = OmegaConf.to_object(conf.spark)

    with open_spark(spark_conf) as spark:
        data_config = BeeformerDataConfig.from_dict(
            quick_load(spark, conf.beeformer.configs.data_config),
        )
        filtered_items = spark.table(conf.beeformer.filtered_items)

        content = (
            spark.table(data_config.content_table)
            .select(
                sf.col("show_id").cast(StringType()).alias("item_id"),
                sf.col("clean_description").cast(StringType()).alias("description"),
            )
            .dropna(subset=["item_id", "description"])
            .dropDuplicates(["item_id"])
            .join(filtered_items, on="item_id", how="inner")
        )

        drop_table(spark, conf.beeformer.content)
        safe_insert_into(
            spark=spark,
            sdf=content,
            table=conf.beeformer.content,
            run_id=run_id,
        )

    logger.info("Done!")
