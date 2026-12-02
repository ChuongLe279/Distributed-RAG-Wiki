"""Tạo SparkSession cho các job. Cấu hình Delta, Kafka và MinIO nằm trong docker/spark-defaults.conf."""
import os
from typing import Any


def get_spark(app_name: str, cores: int = 1, executor_memory: str = "600m", driver_memory: str = "512m") -> Any:
    """Tạo SparkSession.

    Mỗi job chỉ dùng một phần CPU và RAM của Spark worker, để nhiều job chạy cùng lúc được.
    """
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .appName(app_name)
        .config("spark.cores.max", str(cores))
        .config("spark.executor.cores", str(cores))
        .config("spark.executor.memory", executor_memory)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.streaming.stopGracefullyOnShutdown", "true")
        .getOrCreate()
    )
