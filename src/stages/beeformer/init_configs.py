import logging
from datetime import datetime, timedelta
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.models.beeformer.configs.schemas import (
    BeeformerDataConfig,
    BeeformerModelConfig,
)
from src.models.sources_config import SourcesConfig
from src.utils.hdfs_file_manager import quick_load, quick_save
from src.utils.spark import open_spark

logger = logging.getLogger(__name__)


def _get_source_config(product_config: dict[str, Any]) -> dict[str, Any]:
    sources = product_config["data"]["sources"]

    source_cfg = None
    for source in sources:
        if source["type"] == SourcesConfig.beeformer_source_type:
            source_cfg = source

    if source_cfg is None:
        raise ValueError(
            "Source config not found for "
            f"type={SourcesConfig.beeformer_source_type}"
        )

    return source_cfg


def _get_split_strategy(training_cfg: dict[str, Any]) -> str:
    split_strategy = training_cfg.get("split_strategy")

    if split_strategy is None:
        raise ValueError(
            "BeeFormer source_config['training'] must contain split_strategy"
        )

    if split_strategy not in {"global-time-split", "leave-one-out"}:
        raise ValueError(
            "BeeFormer split_strategy must be one of: "
            "global-time-split, leave-one-out"
        )

    return split_strategy


def main(conf: DictConfig) -> None:
    """
    Инициализирует конфигурации BeeFormer модели.
    """
    spark_conf = OmegaConf.to_object(conf.spark)
    data_config_path = conf.beeformer.configs.data_config
    model_config_path = conf.beeformer.configs.model_config

    with open_spark(spark_conf) as spark:
        product_config = quick_load(spark, conf.hdfs_paths.config)
        source_cfg = _get_source_config(product_config)
        source_extra = source_cfg["extra"]

        source_cfg["model"] = source_extra.get("model", {})
        source_cfg["training"] = source_extra.get("training", {})
        source_cfg["save_aerospike"] = source_extra.get("save_aerospike", False)

        data_payload = {
            "interactions_table": product_config["data"]["interactions"],
            "user_features_table": product_config["data"]["user_features"],
            "item_features_table": product_config["data"]["item_features"],
            "user_id_col": product_config["data"]["user_id_col"],
            "item_id_col": product_config["data"]["item_id_col"],
            "event_col": product_config["data"]["event_col"],
            "timestamp_col": product_config["data"]["timestamp_col"],
            "interactions_last_date": product_config["data"].get(
                "interactions_last_date",
                (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"),
            ),
            "interaction_period_days": source_extra["interaction_period_days"],
            "content_table": source_extra["content_table"],
            "event_types": source_extra["event_types"],
            "min_uc": source_extra["min_uc"],
            "min_ic": source_extra["min_ic"],
            "extra_filters": source_extra.get("filters", {}),
        }

        data_cfg = BeeformerDataConfig.from_dict(data_payload)
        model_cfg = BeeformerModelConfig.from_dict(source_cfg)

        quick_save(
            spark=spark,
            data=data_cfg.as_dict(),
            hdfs_path=data_config_path,
            file_type="json",
        )
        quick_save(
            spark=spark,
            data=model_cfg.as_dict(),
            hdfs_path=model_config_path,
            file_type="json",
        )

    logger.info(
        "BeeFormer configs saved to: %s",
        {
            "data_config": data_config_path,
            "model_config": model_config_path,
        },
    )
