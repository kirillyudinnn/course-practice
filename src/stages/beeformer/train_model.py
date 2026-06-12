from datetime import datetime
import logging
import time

from clearml import Task
from omegaconf import DictConfig, OmegaConf

from src.utils.hdfs_file_manager import quick_load
from src.utils.spark import open_spark


class ClearMLConfig:
    project_name: str = "PAO_RECSYS_ALL"
    """Название проекта, в котором будет сохраняться таска обучения"""

    queue: str = "common-single-pv-80gb-a100_PAO_RECSYS_ALL"
    """Название очереди с ресурсами на обучение"""


def main(conf: DictConfig) -> None:
    spark_conf = OmegaConf.to_object(conf.spark)
    now = datetime.now().strftime("%d.%m.%Y %H:%M")
    logger = logging.getLogger()

    with open_spark(spark_conf) as spark:
        task_name = "[ARK-5539]" + f"[{now}]" + " Train BeeFormer " + f"#{conf.service_id}"
        interactions_path = f"s3://{conf.clearml_s3.endpoint}:{conf.clearml_s3.port}/{conf.clearml_s3.bucket}/{conf.beeformer.s3.interactions_path}"
        content_path = f"s3://{conf.clearml_s3.endpoint}:{conf.clearml_s3.port}/{conf.clearml_s3.bucket}/{conf.beeformer.s3.content_path}"
        recommendations_path = f"s3://{conf.clearml_s3.endpoint}:{conf.clearml_s3.port}/{conf.clearml_s3.bucket}/{conf.beeformer.s3.predictions_path}"
        model_params = quick_load(spark, conf.beeformer.configs.model_config)

        parameters = {
            "s3_interactions_path": interactions_path,
            "s3_content_path": content_path,
            "s3_recommendations_path": recommendations_path,
            "service_id": conf.service_id,
            "model_config": model_params,
        }
        task = Task.create(
            project_name=ClearMLConfig.project_name,
            task_name=task_name,
            repo="https://gitlab.services.mts.ru/ecosystem-search/base_recoms",
            branch="feature/beeformer",
            script="src/models/beeformer/run.py",
            packages="",
            requirements_file="./src/models/beeformer/requirements.txt",
        )
        task.connect_configuration(configuration=parameters, name="params")
        Task.enqueue(task=task, queue_name=ClearMLConfig.queue)

        task_id = task.id
        task = Task.get_task(task_id)

        while True:
            status = task.get_status()
            logger.info("Task status is %s", status)

            if status in ("completed",):
                logger.info("Task completed successfully")
                break

            if status in ("failed", "aborted", "stopped"):
                logger.error("Task %s ended with status: %s", task_id, status)
                raise RuntimeError()

            time.sleep(120)

        logger.info("Done!")
