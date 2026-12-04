"""Tầng Silver: đọc Bronze, làm sạch, chia chunk, embed BGE-M3, ghi Milvus rồi xoá revision cũ.

Mỗi micro-batch:
  1. mỗi bài lấy revision mới nhất trong lô, bỏ qua nếu đã xử lý revision bằng hoặc mới hơn;
  2. loại redirect, trang định hướng; làm sạch và chia chunk;
  3. ghi chunk vào silver/chunks;
  4. embed và ghi vào collection Milvus dùng chung với nhánh batch và phần online;
  5. xoá vector và chunk của revision cũ (revision_id < R), kể cả vector cũ do nhánh batch ghi;
  6. ghi bài vào silver/full_article;
  7. ghi vào silver/_article_state là đã xong revision R.

Ghi bản mới xong mới xoá bản cũ, nên bài không lúc nào biến mất khỏi kết quả tìm kiếm. Job dừng giữa chừng thì lần sau
làm lại bài đó; không sinh dữ liệu trùng vì chunk_id cố định và các lệnh ghi chỉ ghi đè hoặc thêm dòng chưa có.
"""
import argparse
from collections.abc import Callable, Iterator
import logging
from typing import Any

import embedding_config
from common import config
from common.deletes import delete_parquet, delete_vectors
from common.milvus_store import ensure_collection, get_client
from common.schemas import CHUNK_COLUMNS, FULL_ARTICLE_COLUMNS
from common.spark import create_table_if_missing, get_spark
from common.wikitext import KIND_OK, classify_and_clean, split_chunks
from medallion.bronze_ingestion import ensure_bronze_table

log = logging.getLogger("silver")

QUERY_NAME = "silver"
SOURCE = embedding_config.SOURCE_STREAM
MAX_FILES_PER_TRIGGER = 20


# bảng Delta

def create_article_table(spark: Any, path: str) -> None:
    """Tạo bảng full_article (Silver hoặc Gold) nếu chưa có."""
    from delta.tables import DeltaTable

    builder = (DeltaTable.createIfNotExists(spark).location(path)
     .addColumn("article_id", "BIGINT").addColumn("revision_id", "BIGINT")
     .addColumn("title", "STRING").addColumn("clean_text", "STRING")
     .addColumn("n_words", "INT").addColumn("n_chunks", "INT")
     .addColumn("updated_at", "TIMESTAMP").addColumn("source", "STRING")
     .addColumn("shard_id", "INT").partitionedBy("shard_id"))
    create_table_if_missing(spark, builder, path)


def create_chunk_table(spark: Any, path: str) -> None:
    """Tạo bảng chunks (Silver hoặc Gold) nếu chưa có."""
    from delta.tables import DeltaTable

    builder = (DeltaTable.createIfNotExists(spark).location(path)
     .addColumn("chunk_id", "STRING").addColumn("article_id", "BIGINT")
     .addColumn("revision_id", "BIGINT").addColumn("chunk_idx", "INT")
     .addColumn("title", "STRING").addColumn("passage", "STRING")
     .addColumn("n_words", "INT").addColumn("source", "STRING")
     .addColumn("shard_id", "INT").partitionedBy("shard_id"))
    create_table_if_missing(spark, builder, path)


def ensure_silver_tables(spark: Any) -> None:
    """Tạo ba bảng Silver (full_article, chunks, _article_state) nếu chưa có."""
    from delta.tables import DeltaTable

    create_article_table(spark, config.SILVER_ARTICLE_PATH)
    create_chunk_table(spark, config.SILVER_CHUNK_PATH)
    builder = (DeltaTable.createIfNotExists(spark).location(config.SILVER_STATE_PATH)
     .addColumn("article_id", "BIGINT").addColumn("revision_id", "BIGINT")
     .addColumn("kind", "STRING").addColumn("processed_at", "TIMESTAMP"))
    create_table_if_missing(spark, builder, config.SILVER_STATE_PATH)


# UDF

def _clean_udf(chunk_words: int) -> Any:
    """pandas_udf làm sạch và chia chunk trong cùng một lượt Python."""
    import pandas as pd
    from pyspark.sql import functions as F

    @F.pandas_udf("kind string, clean_text string, passages array<string>")
    def clean(titles: pd.Series, wikitexts: pd.Series) -> pd.DataFrame:
        results = []
        for title, wikitext in zip(titles, wikitexts):
            kind, clean_text = classify_and_clean(title, wikitext)
            results.append((kind, clean_text, split_chunks(clean_text, chunk_words)))
        return pd.DataFrame(results, columns=["kind", "clean_text", "passages"])

    return clean


def milvus_rows(frame: Any, contents: list[str], vectors: Any) -> list[dict[str, Any]]:
    """Tạo các dòng ghi vào Milvus, mỗi chunk một dòng, đủ các trường trong embedding_config.MILVUS_FIELDS."""
    from common.milvus_store import truncate_utf8

    return [
        {
            "chunk_id": chunk_id, "article_id": int(article_id), "revision_id": int(revision_id),
            "chunk_index": int(chunk_idx), "shard_id": int(shard_id), "source": source,
            "content": truncate_utf8(content), "embedding": vector,
        }
        for chunk_id, article_id, revision_id, chunk_idx, shard_id, source, content, vector in zip(
            frame["chunk_id"], frame["article_id"], frame["revision_id"], frame["chunk_idx"],
            frame["shard_id"], frame["source"], contents, vectors,
        )
    ]


def make_embed_upsert(milvus_uri: str, collection: str, batch_size: int) -> Callable[[Iterator[Any]], Iterator[Any]]:
    """Tạo hàm cho mapInPandas: embed từng chunk bằng model chung rồi ghi thẳng vào Milvus từ executor."""
    def embed_upsert(batches: Iterator[Any]) -> Iterator[Any]:
        import pandas as pd

        from common.encoder import chunk_texts, encode
        from common.milvus_store import get_client, upsert_rows

        client = get_client(milvus_uri)
        for frame in batches:
            if not frame.empty:
                contents = chunk_texts(frame["title"].tolist(), frame["passage"].tolist())
                rows = milvus_rows(frame, contents, encode(contents, batch_size))
                yield pd.DataFrame({"upserted": [upsert_rows(client, rows, collection)]})

    return embed_upsert


# micro-batch

def process_batch(batch_df: Any, batch_id: int) -> dict[str, int]:
    """Xử lý một micro-batch đọc từ Bronze. Trả về số bài, số trang bị loại và số chunk đã ghi."""
    from delta.tables import DeltaTable
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    spark = batch_df.sparkSession

    # 1. Mỗi bài lấy revision mới nhất trong lô; bỏ qua nếu đã xử lý revision bằng hoặc mới hơn.
    newest = Window.partitionBy("article_id").orderBy(F.col("revision_id").desc(), F.col("ingest_time").desc())
    latest = batch_df.withColumn("_rank", F.row_number().over(newest)).where("_rank = 1").drop("_rank")
    # Chỉ đọc trạng thái của các bài trong lô, tránh shuffle cả bảng _article_state.
    done = (spark.read.format("delta").load(config.SILVER_STATE_PATH)
            .join(F.broadcast(batch_df.select("article_id")), "article_id", "left_semi")
            .select("article_id", F.col("revision_id").alias("done_revision")))
    todo = (latest.join(F.broadcast(done), "article_id", "left")
            .where(F.col("done_revision").isNull() | (F.col("revision_id") > F.col("done_revision"))))

    # 2. Loại redirect, trang định hướng; làm sạch wikitext và chia chunk.
    cleaned = (
        todo.withColumn("_c", _clean_udf(config.CHUNK_WORDS)(F.col("title"), F.col("raw_wikitext")))
        .select("article_id", "revision_id", "title", "event_time",
                F.col("_c.kind").alias("kind"), F.col("_c.clean_text").alias("clean_text"),
                F.col("_c.passages").alias("_passages"))
        .withColumn("shard_id", F.floor(F.col("article_id") / config.SHARD_RANGE_SIZE).cast("int"))
        .persist()
    )
    try:
        decisions = [(row.article_id, row.revision_id, row.kind)
                     for row in cleaned.select("article_id", "revision_id", "kind").collect()]
        if not decisions:
            return {"articles": 0, "filtered": 0, "chunks": 0}
        pairs = [(article_id, revision_id) for article_id, revision_id, _ in decisions]
        filtered_ids = [article_id for article_id, _, kind in decisions if kind != KIND_OK]

        # 3. Ghi chunk vào silver/chunks; chỉ thêm chunk chưa có.
        with_passages = cleaned.where(F.col("kind") == KIND_OK)
        chunks = (
            with_passages
            .select("article_id", "revision_id", "title", "shard_id", F.posexplode("_passages").alias("chunk_idx", "passage"))
            .withColumn("chunk_id", F.concat_ws(":", "article_id", "revision_id", "chunk_idx"))
            .withColumn("n_words", F.size(F.split("passage", " ")))
            .withColumn("source", F.lit(SOURCE))
            .select(*CHUNK_COLUMNS)
            .persist()
        )
        try:
            (DeltaTable.forPath(spark, config.SILVER_CHUNK_PATH).alias("t")
             .merge(chunks.alias("s"), "t.chunk_id = s.chunk_id")
             .whenNotMatchedInsertAll().execute())

            # 4. Embed và ghi vào Milvus.
            embed_upsert = make_embed_upsert(config.MILVUS_URI, config.MILVUS_COLLECTION, config.ENCODER_BATCH)
            upserted = (chunks.mapInPandas(embed_upsert, "upserted long")
                        .agg(F.coalesce(F.sum("upserted"), F.lit(0))).collect()[0][0])

            # 5. Xoá dữ liệu của revision cũ: vector trước (của cả hai nhánh), chunk sau.
            delete_vectors(get_client(), pairs)
            chunk_tables = [config.SILVER_CHUNK_PATH] + ([config.GOLD_CHUNK_PATH] if config.SILVER_DELETES_GOLD else [])
            delete_parquet(spark, pairs, chunk_tables)

            # 6. Ghi bài vào full_article; chỉ ghi đè khi revision mới hơn.
            articles = (
                with_passages
                .withColumn("n_words", F.size(F.split("clean_text", "[ \n]+")))
                .withColumn("n_chunks", F.size("_passages"))
                .withColumn("updated_at", F.col("event_time"))
                .withColumn("source", F.lit(SOURCE))
                .select(*FULL_ARTICLE_COLUMNS)
            )
            article_table = DeltaTable.forPath(spark, config.SILVER_ARTICLE_PATH)
            (article_table.alias("t").merge(articles.alias("s"), "t.article_id = s.article_id")
             .whenMatchedUpdateAll(condition="s.revision_id > t.revision_id")
             .whenNotMatchedInsertAll().execute())
            if filtered_ids:
                # Bài vừa thành redirect, trang định hướng hoặc rỗng: xoá dòng full_article cũ.
                tombstones = cleaned.where(F.col("kind") != KIND_OK).select("article_id", "revision_id")
                (article_table.alias("t")
                 .merge(tombstones.alias("s"), "t.article_id = s.article_id AND t.revision_id < s.revision_id")
                 .whenMatchedDelete().execute())
        finally:
            chunks.unpersist()

        # 7. Đánh dấu bài đã xử lý xong revision này.
        state = (cleaned.select("article_id", "revision_id", "kind")
                 .withColumn("processed_at", F.current_timestamp()))
        (DeltaTable.forPath(spark, config.SILVER_STATE_PATH).alias("t")
         .merge(state.alias("s"), "t.article_id = s.article_id")
         .whenMatchedUpdateAll(condition="s.revision_id > t.revision_id")
         .whenNotMatchedInsertAll().execute())
        stats = {"articles": len(decisions) - len(filtered_ids), "filtered": len(filtered_ids), "chunks": int(upserted)}
        log.info("Batch %s: %s", batch_id, stats)
        return stats
    finally:
        cleaned.unpersist()


# streaming

def run_silver(spark: Any, once: bool = False, trigger_seconds: int = 10) -> None:
    """Chạy job Silver: đọc liên tục các dòng mới của bảng bronze/articles và xử lý theo từng micro-batch."""
    ensure_bronze_table(spark)
    ensure_silver_tables(spark)
    ensure_collection(get_client())
    stream = (
        spark.readStream.format("delta")
        .option("maxFilesPerTrigger", MAX_FILES_PER_TRIGGER)
        .load(config.BRONZE_PATH)
    )
    writer = (
        stream.writeStream.queryName(QUERY_NAME)
        .option("checkpointLocation", f"{config.CHECKPOINT_ROOT}/{QUERY_NAME}")
        .foreachBatch(process_batch)
    )
    writer = writer.trigger(availableNow=True) if once else writer.trigger(processingTime=f"{trigger_seconds} seconds")
    query = writer.start()
    query.awaitTermination()
    if query.exception() is not None:
        raise query.exception()


def main() -> None:
    parser = argparse.ArgumentParser(description="Silver: làm sạch, chunk, embed BGE-M3, ghi Milvus, xoá bản cũ.")
    parser.add_argument("--once", action="store_true", help="Xử lý hết Bronze đang có rồi thoát.")
    parser.add_argument("--trigger-seconds", type=int, default=10)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Một executor SILVER_CORES core, mỗi lúc một task: một bản bge-m3, embed bằng SILVER_CORES luồng.
    spark = get_spark("silver", cores=config.SILVER_CORES, task_cpus=config.SILVER_CORES)
    spark.sparkContext.setLogLevel("WARN")
    try:
        run_silver(spark, once=args.once, trigger_seconds=args.trigger_seconds)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
