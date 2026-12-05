"""Tạo SparkSession và bảng Delta cho các job. Cấu hình Delta, Kafka và MinIO nằm trong docker/spark-defaults.conf."""
import logging
import os
import time
from typing import Any

log = logging.getLogger(__name__)

# Số lần chạy builder khi job khác đang tạo cùng bảng; lần thử thứ k+1 chờ k * CREATE_RETRY_SECONDS giây, tổng cộng tối
# đa 28 giây. Khi ba job khởi động cùng lúc, có lần job kia mất khoảng 6 giây mới tạo xong một bảng Silver.
CREATE_ATTEMPTS = 8
CREATE_RETRY_SECONDS = 1.0
# Mã lỗi Delta khi job kia đã bắt đầu tạo bảng nhưng chưa ghi xong commit đầu tiên. Trên S3, thư mục _delta_log đã có
# mà chưa có commit: thư mục bảng "không rỗng mà chưa phải bảng Delta". Trên ổ local, commit được ghi ra file tạm rồi
# mới đổi tên: trong lúc đó _delta_log có file nhưng bảng "không tồn tại".
TABLE_BEING_CREATED = frozenset({"DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION", "DELTA_TABLE_NOT_FOUND"})


def get_spark(app_name: str, cores: int = 1, executor_memory: str = "600m", driver_memory: str = "512m",
              task_cpus: int = 1) -> Any:
    """Tạo SparkSession; mỗi job chỉ lấy một phần CPU và RAM của worker để nhiều job chạy cùng lúc.

    Job nhận ``cores`` core trong một executor. ``task_cpus`` là số CPU mỗi task giữ (spark.task.cpus): bằng ``cores``
    thì mỗi lúc executor chỉ chạy một task, task đó dùng được cả ``cores`` CPU.
    """
    from pyspark.sql import SparkSession

    if not 1 <= task_cpus <= cores:
        raise ValueError(f"task_cpus phải từ 1 đến cores ({cores}), nhận được {task_cpus}.")

    return (
        SparkSession.builder
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .appName(app_name)
        .config("spark.cores.max", str(cores))
        .config("spark.executor.cores", str(cores))
        .config("spark.task.cpus", str(task_cpus))
        .config("spark.executor.memory", executor_memory)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.streaming.stopGracefullyOnShutdown", "true")
        .getOrCreate()
    )


def create_table_if_missing(spark: Any, builder: Any, path: str, attempts: int = CREATE_ATTEMPTS,
                            retry_seconds: float = CREATE_RETRY_SECONDS) -> None:
    """Chạy ``builder`` (``DeltaTable.createIfNotExists(spark).location(path)...``) để tạo bảng nếu chưa có.

    Các job khởi động cùng lúc có thể cùng tạo một bảng: workers và Silver cùng tạo Bronze, Silver và aggregator cùng tạo
    các bảng Silver. Delta chỉ cho một lần tạo thành công. Job còn lại nhận lỗi ghi đồng thời, hoặc một lỗi trong
    ``TABLE_BEING_CREATED`` nếu nó kiểm tra đúng lúc job kia đã tạo ``_delta_log`` mà chưa ghi xong commit đầu. Khi đó
    đợi một chút rồi chạy lại ``builder``: transaction mới đọc lại log, thấy bảng đã có nên không tạo nữa. Không hỏi
    isDeltaTable, vì hàm này đọc bản log còn cache trong JVM, nên vẫn trả về False ngay sau lỗi. Lỗi khác, hoặc vẫn lỗi
    sau ``attempts`` lần, thì báo lên.
    """
    from delta.exceptions import (
        ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException, ProtocolChangedException,
    )
    from pyspark.errors import AnalysisException

    concurrent = (ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException,
                  ProtocolChangedException)
    for attempt in range(1, attempts + 1):
        try:
            builder.execute()
            return
        except (*concurrent, AnalysisException) as error:
            reason = type(error).__name__ if isinstance(error, concurrent) else error.getCondition()
            if not (isinstance(error, concurrent) or reason in TABLE_BEING_CREATED) or attempt == attempts:
                raise
            wait = retry_seconds * attempt
            log.info("Job khác đang tạo bảng %s (%s); chạy lại createIfNotExists sau %g giây.", path, reason, wait)
            time.sleep(wait)
