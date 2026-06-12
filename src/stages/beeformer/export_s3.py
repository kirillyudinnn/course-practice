import logging

from omegaconf import DictConfig, OmegaConf
from onetl.connection.file_df_connection.spark_s3.connection import SparkS3
from onetl.file.format.parquet import Parquet

from src.utils.spark import SPARK_VERSION, open_spark
from src.utils.utils import get_run_id
from utils.s3_utils import export_data_to_s3
from utils.vault import get_vault_data

logger = logging.getLogger(__name__)


def main(conf: DictConfig) -> None:
    """
    Экспортирует подготовленные BeeFormer interactions и content в S3.
    """
    run_id = get_run_id()

    maven_packages = SparkS3.get_packages(spark_version=SPARK_VERSION)
    spark_conf = OmegaConf.to_object(conf.spark)

    maven_packages.extend(spark_conf["spark.jars.packages"])
    spark_conf["spark.jars.packages"] = ",".join(maven_packages)

    spark_conf.update(
        {
            "spark.files": "/usr/lib/jvm/java-11-openjdk-11.0.17.0.8-2.el8_6.x86_64/lib/security/cacerts",
            "spark.driver.extraJavaOptions": "-Djavax.net.ssl.trustStore=/usr/lib/jvm/java-11-openjdk-11.0.17.0.8-2.el8_6.x86_64/lib/security/cacerts",
            "spark.executor.extraJavaOptions": "-Djavax.net.ssl.trustStore=cacerts",
            "spark.hadoop.fs.s3a.comitter.magic.enabled": "true",
            "spark.hadoop.fs.s3a.comitter.name": "magic",
            "spark.rpc.message.maxSize": 1024,
            "spark.hadoop.mapreduce.outputcommiter.factory.scheme.s3a": "org.apache.hadoop.fs.s3a.commit.S3ACommitterFactory",
            "spark.sql.parquet.output.committer.class": "org.apache.spark.internal.io.cloud.BindingParquetOutputCommitter",
            "spark.sql.sources.commitProtocolClass": "org.apache.spark.internal.io.cloud.PathOutputCommitProtocol",
            "spark.hadoop.fs.s3a.path.style.access": "true",
        }
    )

    with open_spark(spark_conf) as spark:
        creds = get_vault_data(
            secrets_path=conf.clearml_s3.secrets_path,
            role_id=conf.vault.role_id,
            secret_id=conf.vault.secret_id,
            host="https://vault.bd.msk.mts.ru/",
        )

        access_key = creds["data"]["AccessKey"]
        secret_key = creds["data"]["SecretKey"]

        file_format = Parquet(compression="uncompressed")

        export_data_to_s3(
            spark=spark,
            source_table=conf.beeformer.interactions,
            s3_host=conf.clearml_s3.endpoint,
            s3_bucket=conf.clearml_s3.bucket,
            s3_target_path=conf.beeformer.s3.interactions_path,
            access_key=access_key,
            secret_key=secret_key,
            file_format=file_format,
        )
        export_data_to_s3(
            spark=spark,
            source_table=conf.beeformer.content,
            s3_host=conf.clearml_s3.endpoint,
            s3_bucket=conf.clearml_s3.bucket,
            s3_target_path=conf.beeformer.s3.content_path,
            access_key=access_key,
            secret_key=secret_key,
            file_format=file_format,
        )

        logger.info("Done! run_id=%s", run_id)
