"""Aggregate: gộp dữ liệu của nhánh batch và nhánh streaming vào tầng Gold, rồi bảo trì Delta và Milvus.

Phía Delta: với mỗi bài, chọn revision mới nhất giữa hai nhánh và ghi vào gold/full_article, gold/chunks.
Mỗi lượt chỉ ghi những bài có revision được chọn khác với bản đang có trong Gold.
Sau đó chạy OPTIMIZE (gom file nhỏ, sắp theo article_id) và VACUUM (xoá hẳn các file không còn dùng).

Phía Milvus: collection wiki_passages chỉ chứa vector của nhánh streaming; nhánh batch (CommonPipeline trong
src/offline/common.py) ghi vào collection riêng. Aggregator xoá vector streaming đã cũ hơn bản batch, yêu cầu Milvus
gộp segment (compaction), ghi log trạng thái và in thống kê.

Các khái niệm trong bài báo Milvus tương ứng với Milvus 2.5 như sau:
  - MemTable và flush: Milvus tự đóng segment đang ghi khi đủ lớn; chỉ gọi flush() khi chạy với --flush.
  - Gộp segment theo tầng: Milvus tự chạy compaction, segment tối đa 1 GB (milvus.yaml); aggregator gọi thêm compact().
  - Xoá không ghi đè tại chỗ: delete(filter=...) chỉ đánh dấu xoá, compaction mới xoá hẳn dữ liệu.
  - Tạo index bất đồng bộ: index HNSW khai báo một lần lúc tạo collection, Milvus tự build index cho segment đã đóng.
  - Snapshot isolation: tìm kiếm dùng consistency_level="Bounded" (mặc định của collection).

Aggregator là tiến trình duy nhất được ghi vào các bảng Gold.
"""
import argparse
import json
import logging
import time
from typing import Any

from common import config
from common.deletes import delete_parquet_df, delete_vectors
from common.milvus_store import count_entities, ensure_collection, get_client
from common.schemas import CHUNK_COLUMNS, EMBEDDING_DIM, FULL_ARTICLE_COLUMNS
from common.spark import get_spark
from medallion.silver_pyspark_dpr import create_article_table, create_chunk_table, ensure_silver_tables

log = logging.getLogger("aggregator")

COMPACTION_POLL_SECONDS = 2
COMPACTION_TIMEOUT_SECONDS = 300
EXPORT_PAGE = 1000
EXPORT_WRITE_ROWS = 20_000
# Tên cột trong hai bảng Delta mà CommonPipeline (src/offline/common.py) ghi ra, khác với tên chuẩn của Gold.
BATCH_ARTICLE_RENAMES = {"content": "clean_text"}
BATCH_CHUNK_RENAMES = {"chunk_index": "chunk_idx", "content": "passage"}


# Delta

def _read_batch(spark: Any, path: str, renames: dict[str, str]) -> Any:
    """Đọc một bảng của nhánh batch, đổi tên cột theo BATCH_COLUMN_MAP rồi theo ``renames``.

    Chỉ đổi tên khi bảng chưa có cột mang tên chuẩn. Trả về None nếu bảng chưa tồn tại.
    """
    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    if not path or not DeltaTable.isDeltaTable(spark, path):
        return None
    frame = spark.read.format("delta").load(path)
    for mapping in (config.BATCH_COLUMN_MAP, renames):
        for batch_name, standard_name in mapping.items():
            if batch_name in frame.columns and standard_name not in frame.columns:
                frame = frame.withColumnRenamed(batch_name, standard_name)
    if "article_id" in frame.columns:
        frame = (frame.withColumn("source", F.lit("batch"))
                 .withColumn("shard_id", F.floor(F.col("article_id") / config.SHARD_RANGE_SIZE).cast("int")))
    return frame


def _check_batch_columns(articles: Any, chunks: Any) -> None:
    """Báo lỗi nếu bảng batch thiếu cột mà _batch_to_gold không tự tính được."""
    for frame, columns, derivable, path in (
        (articles, FULL_ARTICLE_COLUMNS, {"n_words", "n_chunks", "updated_at"}, config.BATCH_ARTICLE_PATH),
        (chunks, CHUNK_COLUMNS, {"chunk_id", "title", "n_words"}, config.BATCH_CHUNK_PATH),
    ):
        missing = [column for column in columns if column not in frame.columns and column not in derivable]
        if missing:
            raise ValueError(f"Bảng batch {path} thiếu cột {missing}; khai báo ánh xạ trong BATCH_COLUMN_MAP.")


def _batch_to_gold(articles: Any, chunks: Any) -> tuple[Any, Any]:
    """Đưa hai bảng batch về đúng cột của Gold, tính các cột còn thiếu từ dữ liệu sẵn có.

    Bảng của CommonPipeline không có n_words, n_chunks, updated_at, chunk_id và title của chunk: n_words đếm số từ,
    n_chunks đếm số chunk của bài, updated_at để trống, chunk_id ghép từ article_id:revision_id:chunk_idx.
    Passage của CommonPipeline có dạng "title\\n\\nnội dung", nên title lấy từ bảng bài và được cắt khỏi đầu passage.
    """
    from pyspark.sql import functions as F

    pair = ["article_id", "revision_id"]
    if "title" not in chunks.columns:
        has_title = F.col("passage").startswith(F.concat(F.col("title"), F.lit("\n\n")))
        chunks = (chunks.join(articles.select(*pair, "title"), pair, "left")
                  .withColumn("passage", F.when(has_title, F.expr("substring(passage, length(title) + 3)"))
                              .otherwise(F.col("passage"))))
    if "chunk_id" not in chunks.columns:
        chunks = chunks.withColumn("chunk_id", F.concat_ws(":", "article_id", "revision_id", "chunk_idx"))
    if "n_words" not in chunks.columns:
        chunks = chunks.withColumn("n_words", F.size(F.split("passage", r"\s+")))
    if "n_words" not in articles.columns:
        articles = articles.withColumn("n_words", F.size(F.split("clean_text", r"\s+")))
    if "n_chunks" not in articles.columns:
        counts = chunks.groupBy(*pair).agg(F.count("*").cast("int").alias("n_chunks"))
        articles = (articles.join(counts, pair, "left")
                    .withColumn("n_chunks", F.coalesce(F.col("n_chunks"), F.lit(0))))
    if "updated_at" not in articles.columns:
        articles = articles.withColumn("updated_at", F.lit(None).cast("timestamp"))
    return articles.select(*FULL_ARTICLE_COLUMNS), chunks.select(*CHUNK_COLUMNS)


def aggregate_delta(spark: Any) -> dict[str, Any]:
    """Gộp nhánh batch và nhánh streaming vào Gold.

    Bước chọn revision chỉ đọc các cột khoá. Văn bản và chunk chỉ được đọc, ghi cho những bài có revision được chọn
    khác với bản đang có trong Gold. Thứ tự ghi: thêm chunk của revision mới, xoá chunk của revision cũ, sau cùng
    mới cập nhật bài. Nếu lượt chạy dừng giữa chừng, bài chưa được cập nhật nên lượt sau xử lý lại từ đầu.
    """
    from delta.tables import DeltaTable
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ensure_silver_tables(spark)
    create_article_table(spark, config.GOLD_ARTICLE_PATH)
    create_chunk_table(spark, config.GOLD_CHUNK_PATH)

    keys = ["article_id", "revision_id", "source"]
    silver_articles = spark.read.format("delta").load(config.SILVER_ARTICLE_PATH)
    batch_articles = _read_batch(spark, config.BATCH_ARTICLE_PATH, BATCH_ARTICLE_RENAMES)
    batch_chunks = _read_batch(spark, config.BATCH_CHUNK_PATH, BATCH_CHUNK_RENAMES)
    has_batch = batch_articles is not None and batch_chunks is not None
    candidates = silver_articles.select(*keys)
    if has_batch:
        _check_batch_columns(batch_articles, batch_chunks)
        candidates = candidates.unionByName(batch_articles.select(*keys))

    # Với mỗi bài, chọn revision lớn nhất. Nếu hai nhánh có cùng revision thì lấy bản của nhánh streaming.
    newest = Window.partitionBy("article_id").orderBy(
        F.col("revision_id").desc(), F.when(F.col("source") == "stream", 0).otherwise(1),
    )
    # Loại bài mà nhánh streaming đã ghi nhận là redirect, trang định hướng hoặc rỗng ở cùng revision hoặc mới hơn.
    # keep_revision lấy revision đó cộng 1, để bước xoá (revision_id < keep_revision) gỡ được cả bản cùng revision:
    # nhánh batch không lọc trang định hướng, nên có thể đã ghi trang đó vào Gold.
    tombstones = (spark.read.format("delta").load(config.SILVER_STATE_PATH)
                  .where(F.col("kind") != "ok")
                  .select("article_id", (F.col("revision_id") + 1).alias("keep_revision")))
    winners = (
        candidates.withColumn("_rank", F.row_number().over(newest)).where("_rank = 1").drop("_rank")
        .join(tombstones, "article_id", "left")
        .where(F.col("keep_revision").isNull() | (F.col("revision_id") >= F.col("keep_revision")))
        .drop("keep_revision")
        .persist()
    )
    # Bài cần ghi: chưa có trong Gold, có revision mới hơn, hoặc cùng revision nhưng nay chọn bản của nhánh kia.
    gold = (spark.read.format("delta").load(config.GOLD_ARTICLE_PATH)
            .select("article_id", F.col("revision_id").alias("gold_revision"), F.col("source").alias("gold_source")))
    changed = (
        winners.join(gold, "article_id", "left")
        .where(F.col("gold_revision").isNull() | (F.col("revision_id") > F.col("gold_revision"))
               | ((F.col("revision_id") == F.col("gold_revision")) & (F.col("source") != F.col("gold_source"))))
        .select(*keys)
        .persist()
    )
    try:
        if changed.count():
            articles = silver_articles.select(*FULL_ARTICLE_COLUMNS).join(changed, keys, "left_semi")
            chunks = (spark.read.format("delta").load(config.SILVER_CHUNK_PATH)
                      .select(*CHUNK_COLUMNS).join(changed, keys, "left_semi"))
            batch_keys = changed.where(F.col("source") == "batch").select("article_id", "revision_id")
            if has_batch and not batch_keys.isEmpty():
                pair = ["article_id", "revision_id"]
                batch_gold_articles, batch_gold_chunks = _batch_to_gold(
                    batch_articles.join(batch_keys, pair, "left_semi").dropDuplicates(pair),
                    batch_chunks.join(batch_keys, pair, "left_semi"),
                )
                articles = articles.unionByName(batch_gold_articles)
                chunks = chunks.unionByName(batch_gold_chunks)
            # 1. Thêm chunk của revision được chọn. Chunk trùng chunk_id nhưng thuộc nhánh kia (hai nhánh cùng
            #    revision) thì ghi đè.
            (DeltaTable.forPath(spark, config.GOLD_CHUNK_PATH).alias("t")
             .merge(chunks.alias("s"), "t.chunk_id = s.chunk_id")
             .whenMatchedUpdateAll(condition="t.source <> s.source")
             .whenNotMatchedInsertAll().execute())
            # 2. Xoá chunk của revision cũ hơn và chunk còn sót của nhánh kia ở cùng revision.
            (DeltaTable.forPath(spark, config.GOLD_CHUNK_PATH).alias("t")
             .merge(changed.alias("s"), "t.article_id = s.article_id")
             .whenMatchedDelete(condition="t.revision_id < s.revision_id"
                                          " OR (t.revision_id = s.revision_id AND t.source <> s.source)")
             .execute())
            # 3. Cập nhật bài sau cùng, làm dấu "đã xong" cho bài.
            (DeltaTable.forPath(spark, config.GOLD_ARTICLE_PATH).alias("t")
             .merge(articles.alias("s"), "t.article_id = s.article_id")
             .whenMatchedUpdateAll(condition="s.revision_id > t.revision_id"
                                             " OR (s.revision_id = t.revision_id AND s.source <> t.source)")
             .whenNotMatchedInsertAll().execute())
        # 4. Xoá khỏi Gold những bài đã thành redirect, trang định hướng hoặc rỗng.
        delete_parquet_df(spark, tombstones, [config.GOLD_CHUNK_PATH])
        (DeltaTable.forPath(spark, config.GOLD_ARTICLE_PATH).alias("t")
         .merge(tombstones.alias("s"), "t.article_id = s.article_id AND t.revision_id < s.keep_revision")
         .whenMatchedDelete().execute())
        # 5. Nếu một bài có ở cả hai nhánh và bản batch mới hơn, vector của bản streaming cũ vẫn còn trong Milvus,
        #    vì job Silver không biết revision của nhánh batch. Xoá các vector đó ở đây.
        stream_side = silver_articles.select("article_id", F.col("revision_id").alias("stream_revision"))
        superseded = [
            (row.article_id, row.revision_id)
            for row in winners.where(F.col("source") == "batch").join(stream_side, "article_id")
            .where(F.col("revision_id") > F.col("stream_revision")).select("article_id", "revision_id").collect()
        ]
        if superseded:
            delete_vectors(get_client(), superseded)
    finally:
        changed.unpersist()
        winners.unpersist()
    return gold_stats(spark)


def gold_stats(spark: Any) -> dict[str, Any]:
    """Đếm số dòng của hai bảng Gold, chia theo nguồn (batch hoặc stream)."""
    def by_source(path: str) -> dict[str, int]:
        rows = spark.read.format("delta").load(path).groupBy("source").count().collect()
        return {row["source"]: row["count"] for row in rows}

    return {
        "gold_full_article_by_source": by_source(config.GOLD_ARTICLE_PATH),
        "gold_chunks_by_source": by_source(config.GOLD_CHUNK_PATH),
    }


def maintain_delta(spark: Any, retention_hours: int | None = None) -> None:
    """Bảo trì hai bảng Gold: OPTIMIZE gom file nhỏ và sắp theo article_id, VACUUM xoá hẳn các file không còn dùng."""
    from delta.tables import DeltaTable

    retention_hours = config.VACUUM_RETENTION_HOURS if retention_hours is None else retention_hours
    if retention_hours < 168:
        # Delta mặc định không cho VACUUM xoá file mới hơn 7 ngày. Chỉ tắt kiểm tra này khi retention_hours dưới 168.
        spark.conf.set("spark.databricks.delta.retentionDurationCheck.enabled", "false")
    # Ghi mỗi lần VACUUM vào lịch sử bảng để sau này kiểm tra lại được.
    spark.conf.set("spark.databricks.delta.vacuum.logging.enabled", "true")
    for path in (config.GOLD_ARTICLE_PATH, config.GOLD_CHUNK_PATH):
        table = DeltaTable.forPath(spark, path)
        table.optimize().executeZOrderBy("article_id")
        table.vacuum(retention_hours)


# Milvus

def maintain_milvus(client: Any, flush: bool = False) -> dict[str, Any]:
    """Yêu cầu Milvus gộp segment (compaction), chờ xong và trả về trạng thái."""
    collection = ensure_collection(client)
    if flush:
        client.flush(collection)
    job_id = client.compact(collection)
    state = "Completed"
    deadline = time.monotonic() + COMPACTION_TIMEOUT_SECONDS
    while job_id not in (None, -1) and time.monotonic() < deadline:
        state = str(client.get_compaction_state(job_id))
        if state == "Completed":
            break
        time.sleep(COMPACTION_POLL_SECONDS)
    log.info("Milvus compaction job %s: %s", job_id, state)
    return {"compaction_job": job_id, "compaction_state": state}


def _segment_state(value: Any) -> str:
    """Đổi mã trạng thái segment từ số sang tên, ví dụ Flushed."""
    from pymilvus.grpc_gen import common_pb2

    try:
        return common_pb2.SegmentState.Name(int(value))
    except (ValueError, TypeError):
        return str(value)


def milvus_stats(client: Any) -> dict[str, Any]:
    """Thống kê collection: số dòng, danh sách segment và dung lượng bộ nhớ đang dùng."""
    collection = ensure_collection(client)
    connection = client._get_connection()  # MilvusClient 2.5 chưa có hàm lấy thông tin segment, nên gọi qua kết nối bên dưới
    persistent = connection.get_persistent_segment_infos(collection)
    loaded = connection.get_query_segment_info(collection)
    return {
        "entities": count_entities(client, name=collection),
        "row_count_with_deleted": int(client.get_collection_stats(collection)["row_count"]),
        "persistent_segments": [
            {"segment_id": int(info.segmentID), "num_rows": int(info.num_rows), "state": _segment_state(info.state)}
            for info in persistent
        ],
        "loaded_segments": len(loaded),
        "loaded_mem_size_bytes": int(sum(info.mem_size for info in loaded)),
    }


# sharding

def export_shard(shard_id: int, out_path: str, spark: Any | None = None, client: Any | None = None) -> dict[str, int]:
    """Xuất dữ liệu của một shard ra Parquet, để sau này nạp vào các node phân tán.

    Ghi ba thư mục dưới ``out_path``: full_article và chunks (lấy từ Gold), vectors (chunk_id và embedding,
    lấy từ Milvus, nên chỉ có vector của nhánh streaming).
    """
    import numpy as np
    import pandas as pd
    from pyspark.sql import functions as F

    spark = spark or get_spark("export-shard")
    client = client or get_client()
    shard_id = int(shard_id)
    out_path = out_path.rstrip("/")
    articles = spark.read.format("delta").load(config.GOLD_ARTICLE_PATH).where(F.col("shard_id") == shard_id)
    chunks = spark.read.format("delta").load(config.GOLD_CHUNK_PATH).where(F.col("shard_id") == shard_id)
    articles.write.mode("overwrite").parquet(f"{out_path}/full_article")
    chunks.write.mode("overwrite").parquet(f"{out_path}/chunks")

    schema = "chunk_id string, article_id long, revision_id long, shard_id int, embedding array<float>"
    spark.createDataFrame([], schema).write.mode("overwrite").parquet(f"{out_path}/vectors")
    iterator = client.query_iterator(
        collection_name=ensure_collection(client), batch_size=EXPORT_PAGE, filter=f"shard_id == {shard_id}",
        output_fields=["chunk_id", "article_id", "revision_id", "shard_id", "embedding"],
        consistency_level="Strong",
    )
    # Gom nhiều trang rồi mới ghi, thay vì một job Spark và một file Parquet nhỏ cho mỗi trang. Vector giữ dạng numpy
    # và chuyển sang Spark qua Arrow, tốn ít RAM hơn nhiều so với list float của Python.
    arrow = "spark.sql.execution.arrow.pyspark.enabled"
    arrow_before = spark.conf.get(arrow, "false")
    spark.conf.set(arrow, "true")

    def write(rows: list[tuple]) -> None:
        assert all(len(row[4]) == EMBEDDING_DIM for row in rows)
        frame = pd.DataFrame(rows, columns=["chunk_id", "article_id", "revision_id", "shard_id", "embedding"])
        spark.createDataFrame(frame, schema).write.mode("append").parquet(f"{out_path}/vectors")

    rows: list[tuple] = []
    vectors = 0
    try:
        while True:
            page = iterator.next()
            if not page:
                break
            rows.extend((row["chunk_id"], int(row["article_id"]), int(row["revision_id"]), int(row["shard_id"]),
                         np.asarray(row["embedding"], dtype=np.float32)) for row in page)
            if len(rows) >= EXPORT_WRITE_ROWS:
                write(rows)
                vectors += len(rows)
                rows = []
        if rows:
            write(rows)
            vectors += len(rows)
    finally:
        iterator.close()
        spark.conf.set(arrow, arrow_before)
    return {"shard_id": shard_id, "articles": articles.count(), "chunks": chunks.count(), "vectors": vectors}


# vòng chạy

def run_once(spark: Any, client: Any, flush: bool = False, retention_hours: int | None = None,
             maintain: bool = True) -> dict[str, Any]:
    """Chạy một lượt: gộp vào Gold, bảo trì Delta, bảo trì Milvus. Trả về thống kê."""
    report: dict[str, Any] = aggregate_delta(spark)
    if maintain:
        maintain_delta(spark, retention_hours)
    report["milvus"] = {**maintain_milvus(client, flush=flush), **milvus_stats(client)}
    log.info("Thống kê: %s", json.dumps(report, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate batch + streaming vào Gold, bảo trì Delta và Milvus.")
    parser.add_argument("--once", action="store_true", help="Chạy một lượt rồi thoát.")
    parser.add_argument("--interval-minutes", type=float, default=10.0)
    parser.add_argument("--flush", action="store_true", help="Gọi flush() Milvus trước khi compact (đợt nạp lớn, test).")
    parser.add_argument("--vacuum-retention-hours", type=int, help="Mặc định lấy VACUUM_RETENTION_HOURS (168).")
    parser.add_argument("--export-shard", type=int, help="Chỉ xuất một shard ra Parquet rồi thoát.")
    parser.add_argument("--out", help="Thư mục đích cho --export-shard, ví dụ s3a://lakehouse/export/shard_0.")
    args = parser.parse_args()
    if args.export_shard is not None and not args.out:
        parser.error("--export-shard cần --out.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    spark = get_spark("storage-aggregator")
    spark.sparkContext.setLogLevel("WARN")
    client = get_client()
    try:
        if args.export_shard is not None:
            print(json.dumps(export_shard(args.export_shard, args.out, spark, client), ensure_ascii=False))
            return
        while True:
            report = run_once(spark, client, flush=args.flush, retention_hours=args.vacuum_retention_hours)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.once:
                return
            time.sleep(args.interval_minutes * 60)
    except KeyboardInterrupt:
        log.info("Dừng theo yêu cầu.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
