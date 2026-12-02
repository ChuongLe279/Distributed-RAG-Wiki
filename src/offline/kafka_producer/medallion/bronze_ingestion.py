"""Tầng Bronze: lưu nguyên văn mọi message nhận được từ Kafka. Chỉ ghi thêm, không gộp bản trùng, không xoá."""
from typing import Any

from common import config

BRONZE_COLUMNS = [
    "article_id", "revision_id", "title", "raw_wikitext", "event_type", "event_time", "source",
    "kafka_topic", "kafka_partition", "kafka_offset", "ingest_time", "ingest_date",
]


def write_bronze(batch_df: Any, txn_app_id: str | None = None, txn_version: int | None = None) -> None:
    """Ghi một lô message vào bảng bronze/articles.

    ``batch_df`` gồm các trường của message và ba cột do Kafka cung cấp: topic, partition, offset.
    Hàm thêm hai cột thời điểm nhận (ingest_time, ingest_date) rồi ghi nối vào cuối bảng.

    Nếu truyền ``txn_app_id`` và ``txn_version`` (số thứ tự của micro-batch), Delta sẽ bỏ qua lần ghi lặp lại
    của cùng một micro-batch. Nhờ đó job chạy lại sau sự cố không tạo dòng trùng.
    """
    from pyspark.sql import functions as F

    bronze = (
        batch_df
        .withColumn("event_time", F.col("event_time").cast("timestamp"))
        .withColumnRenamed("topic", "kafka_topic")
        .withColumn("kafka_partition", F.col("partition").cast("int"))
        .withColumn("kafka_offset", F.col("offset").cast("long"))
        .withColumn("ingest_time", F.current_timestamp())
        .withColumn("ingest_date", F.to_date(F.col("ingest_time")))
        .select(*BRONZE_COLUMNS)
    )
    writer = bronze.write.format("delta").mode("append").partitionBy("ingest_date")
    if txn_app_id is not None and txn_version is not None:
        writer = writer.option("txnAppId", txn_app_id).option("txnVersion", int(txn_version))
    writer.save(config.BRONZE_PATH)


def ensure_bronze_table(spark: Any) -> None:
    """Tạo bảng Bronze nếu chưa có.

    Phải tạo trước khi chạy worker: nếu hai worker cùng tạo bảng trong lần ghi đầu tiên thì Delta báo lỗi xung đột.
    """
    from delta.tables import DeltaTable

    (DeltaTable.createIfNotExists(spark)
     .location(config.BRONZE_PATH)
     .addColumn("article_id", "BIGINT")
     .addColumn("revision_id", "BIGINT")
     .addColumn("title", "STRING")
     .addColumn("raw_wikitext", "STRING")
     .addColumn("event_type", "STRING")
     .addColumn("event_time", "TIMESTAMP")
     .addColumn("source", "STRING")
     .addColumn("kafka_topic", "STRING")
     .addColumn("kafka_partition", "INT")
     .addColumn("kafka_offset", "BIGINT")
     .addColumn("ingest_time", "TIMESTAMP")
     .addColumn("ingest_date", "DATE")
     .partitionedBy("ingest_date")
     .execute())
