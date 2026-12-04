"""Tạo SparkSession và bảng Delta cho các job. Cấu hình Delta, Kafka và MinIO nằm trong docker/spark-defaults.conf."""
import logging
import os
from typing import Any

log = logging.getLogger(__name__)


def get_spark(app_name: str, cores: int = 1, executor_memory: str = "600m", driver_memory: str = "512m") -> Any:
    """Tạo SparkSession; mỗi job chỉ lấy một phần CPU và RAM của worker để nhiều job chạy cùng lúc."""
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


def create_table_if_missing(spark: Any, builder: Any, path: str) -> None:
    """Chạy ``builder`` (``DeltaTable.createIfNotExists(spark).location(path)...``) để tạo bảng nếu chưa có.

    Các job khởi động cùng lúc có thể cùng tạo một bảng: workers và Silver cùng tạo Bronze, Silver và aggregator cùng tạo
    các bảng Silver. Delta chỉ cho một lần tạo thành công, job còn lại nhận lỗi ghi đồng thời. Khi đó chạy lại
    ``builder`` một lần: transaction mới đọc lại log, thấy bảng đã có nên không tạo nữa. Không hỏi isDeltaTable, vì hàm
    này đọc bản log còn cache trong JVM, nên vẫn trả về False ngay sau lỗi. Lỗi khác, hoặc lần chạy lại vẫn lỗi, thì báo lên.
    """
    from delta.exceptions import (
        ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException, ProtocolChangedException,
    )

    try:
        builder.execute()
    except (ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException,
            ProtocolChangedException) as error:
        log.info("Job khác vừa tạo bảng %s (%s); chạy lại createIfNotExists.", path, type(error).__name__)
        builder.execute()
