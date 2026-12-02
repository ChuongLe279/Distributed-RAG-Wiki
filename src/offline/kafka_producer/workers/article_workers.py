"""Hai Kafka worker (bài mới, bài được sửa), mỗi worker là một Spark Structured Streaming query.

Mỗi worker đọc một topic, lưu vị trí đã đọc (checkpoint) riêng trên MinIO, và ghi nguyên văn message vào Bronze.
Message lỗi được chuyển sang topic DLQ (dead-letter queue) kèm lý do; worker vẫn chạy tiếp.

Worker không xoá dữ liệu cũ. Việc xoá chunk và vector của revision cũ do job Silver làm sau khi đã ghi xong
revision mới; xem common/deletes.py.
"""
import argparse
import json
import logging
from typing import Any

from common import config
from common.schemas import validate_message
from common.spark import get_spark
from medallion.bronze_ingestion import ensure_bronze_table, write_bronze

log = logging.getLogger("article_workers")

WORKER_NEW = "worker_new_article"
WORKER_UPDATED = "worker_updated_article"
MAX_OFFSETS_PER_TRIGGER = 500


def dlq_reason(value: str | None) -> str | None:
    """Kiểm tra nội dung một message. Trả về None nếu hợp lệ, hoặc lý do lỗi để ghi vào DLQ."""
    if value is None:
        return "message rỗng"
    try:
        message = json.loads(value)
    except (ValueError, RecursionError) as error:
        return f"JSON hỏng: {getattr(error, 'msg', error)}"
    return validate_message(message)


def _message_schema() -> Any:
    from pyspark.sql import types as T

    return T.StructType([
        T.StructField("article_id", T.LongType()),
        T.StructField("revision_id", T.LongType()),
        T.StructField("title", T.StringType()),
        T.StructField("raw_wikitext", T.StringType()),
        T.StructField("event_type", T.StringType()),
        T.StructField("event_time", T.StringType()),
        T.StructField("source", T.StringType()),
    ])


def process_batch(batch_df: Any, batch_id: int, worker_name: str) -> None:
    """Xử lý một micro-batch: message hợp lệ ghi vào Bronze, message lỗi gửi sang topic DLQ."""
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    # useArrow: Spark gửi message sang Python theo lô Arrow thay vì pickle từng dòng, nhanh hơn với wikitext dài.
    reason = F.udf(dlq_reason, T.StringType(), useArrow=True)
    checked = (
        batch_df
        .select("key", F.col("value").cast("string").alias("value"), "topic", "partition", "offset")
        .withColumn("reason", reason(F.col("value")))
        .persist()
    )
    try:
        valid = (
            checked.where(F.col("reason").isNull())
            .withColumn("message", F.from_json(F.col("value"), _message_schema()))
            .select("message.*", "topic", "partition", "offset")
        )
        write_bronze(valid, txn_app_id=f"bronze-{worker_name}", txn_version=batch_id)
        dead = checked.where(F.col("reason").isNotNull()).select(
            "key",
            F.to_json(F.struct(
                F.col("reason"),
                F.col("value").alias("raw_value"),
                F.col("topic").alias("source_topic"),
                F.col("partition").alias("source_partition"),
                F.col("offset").alias("source_offset"),
                F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("failed_at"),
            )).alias("value"),
        )
        (dead.write.format("kafka")
         .option("kafka.bootstrap.servers", config.KAFKA_BOOTSTRAP)
         .option("kafka.max.request.size", config.KAFKA_MAX_MESSAGE_BYTES)
         .option("topic", config.TOPIC_DLQ)
         .save())
    finally:
        checked.unpersist()


def start_worker(spark: Any, topic: str, worker_name: str, once: bool = False, trigger_seconds: int = 5) -> Any:
    """Khởi động một worker đọc ``topic``. Với ``once=True``, worker xử lý hết message đang có rồi dừng."""
    stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", config.KAFKA_BOOTSTRAP)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
        .load()
    )
    writer = (
        stream.writeStream.queryName(worker_name)
        .option("checkpointLocation", f"{config.CHECKPOINT_ROOT}/{worker_name}")
        .foreachBatch(lambda batch_df, batch_id: process_batch(batch_df, batch_id, worker_name))
    )
    writer = writer.trigger(availableNow=True) if once else writer.trigger(processingTime=f"{trigger_seconds} seconds")
    return writer.start()


def run_workers(spark: Any, once: bool = False, trigger_seconds: int = 5) -> None:
    """Chạy cả hai worker trong cùng một tiến trình Spark, để chỉ có một tiến trình ghi vào bảng Bronze."""
    ensure_bronze_table(spark)
    queries = [
        start_worker(spark, config.TOPIC_NEW, WORKER_NEW, once, trigger_seconds),
        start_worker(spark, config.TOPIC_UPDATED, WORKER_UPDATED, once, trigger_seconds),
    ]
    if once:
        for query in queries:
            query.awaitTermination()
            if query.exception() is not None:
                raise query.exception()
    else:
        spark.streams.awaitAnyTermination()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka worker new/updated article -> Bronze.")
    parser.add_argument("--once", action="store_true", help="Xử lý hết message đang có rồi thoát.")
    parser.add_argument("--trigger-seconds", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    spark = get_spark("article-workers")
    spark.sparkContext.setLogLevel("WARN")
    try:
        run_workers(spark, once=args.once, trigger_seconds=args.trigger_seconds)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
