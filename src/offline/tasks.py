from __future__ import annotations
from typing import Iterator
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat_ws, floor, lit, udf, trim, posexplode, length
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    IntegerType,
    StringType,
    ArrayType,
    FloatType
)
from pyspark.sql import DataFrame
from pathlib import Path
# Model, collection và schema Milvus dùng chung với nhánh streaming và phần online.
from embedding_config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MILVUS_COLLECTION,
    MILVUS_FIELDS,
    SHARD_RANGE_SIZE,
    SOURCE_BATCH,
    chunk_content,
    embed_texts,
    ensure_collection,
)

def create_article_dataframe(xml_data) -> DataFrame:
    """
    Đọc Wikipedia XML dump thành Spark DataFrame.
    xml_data: đường dẫn tới file .xml.
    Dataframe sẽ có dạng:
        article_id
        revision_id
        title
        content
    """
    spark = SparkSession.builder.getOrCreate()


    page_schema = StructType([
        StructField("id", LongType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("ns", IntegerType(), nullable=True),
        StructField("redirect", StructType([
            StructField("_title", StringType(), nullable=True),
        ]), nullable=True),
        StructField("revision", StructType([
            StructField("id", LongType(), nullable=True),
            StructField("text", StructType([
                StructField("_VALUE", StringType(), nullable=True),
            ]), nullable=True),
        ]), nullable=True),
    ])

    pages = (
        spark.read
        .format("xml")
        .option("rowTag", "page")
        .option("valueTag", "_VALUE")
        .option("mode", "FAILFAST")
        .schema(page_schema)
        .load(str(xml_data))
    )

    # Lọc trước khi chọn cột
    articles = pages.filter((col("ns") == 0) & col("redirect").isNull()).select(
        col("id").alias("article_id"),
        col("revision.id").alias("revision_id"),
        col("title"),
        col("revision.text._VALUE").alias("content"),
    )
    articles = articles.repartition(4)

    @udf(returnType=StringType(), useArrow=False)
    def strip_wikitext(text):
        """Cái này là thư viện dùng để làm sạch file xml từ wiki dump."""
        import mwparserfromhell
        if not text:
            return ""
        return mwparserfromhell.parse(text).strip_code(normalize=True, collapse=True).strip()

    articles = articles.withColumn("content", strip_wikitext(col("content")))
    return articles.filter(col("content").isNotNull() & (trim(col("content")) != ""))

def create_chunk_dataframe(articles: DataFrame, chunk_size: int) -> DataFrame:
    """
    Đọc article dataframe, với mỗi article thì split nó ra thành chunk 200 chữ.
    Dataframe sẽ có dạng:
        article_id
        revision_id
        chunk_index: thứ tự của chunk trong article.
        content
    Đầu mỗi chunk sẽ được + title.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    
    @udf(returnType=ArrayType(StringType()), useArrow=False)
    def split_content(content, title):
        words = (content or "").split()
        title = (title or "").strip()

        chunks = []
        for start in range(0, len(words), chunk_size):
            text = " ".join(words[start:start + chunk_size])
            chunks.append(chunk_content(title, text))
        return chunks
    
    return articles.select(
        col("article_id"),
        col("revision_id"),
        posexplode(split_content(col("content"), col("title"))).alias("chunk_index", "content"),
    )



def embed_chunks(chunk: DataFrame, model_name: str = EMBEDDING_MODEL, batch_size: int = 32) -> DataFrame:
    """
    Gán thêm cột embedding cho từng chunk.
    Chunk dataframe sẽ có dạng này:
        article_id
        revision_id
        chunk_index: thứ tự của chunk trong article.
        content
        embedding
    """
    # Thêm cột embedding
    output_schema = StructType(
        chunk.schema.fields + [StructField("embedding", ArrayType(FloatType()), True)]
    )
    def embedding(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        encoded = 0
        next_report = 0
        for pdf in iterator:
            # Bỏ qua nếu batch rỗng
            if pdf.empty:
                continue

            # Chuyển cột content thành list để encode theo batch
            texts = pdf["content"].fillna("").tolist()

            # Encode toàn bộ batch trong pandas DataFrame, cùng cách embed với nhánh streaming
            # (chuẩn hoá L2, cắt ở EMBEDDING_MAX_TOKENS token, model nạp một lần cho mỗi tiến trình).
            embeddings = embed_texts(texts, batch_size=batch_size, model_name=model_name)

            # Gán kết quả vào cột mới (chuyển về list of floats cho Spark)
            pdf["embedding"] = embeddings.tolist()
            encoded += len(pdf)
            if encoded >= next_report:
                print(f"Chunks embedded in this partition: {encoded}", flush=True)
                next_report = encoded + 1024
            yield pdf
    
    return chunk.mapInPandas(embedding, schema=output_schema)

def index_chunk(chunk: DataFrame, vector_store: str, collection_name = MILVUS_COLLECTION, batch_size = 1000) -> int:
    """
    Nhét toàn bộ cột embedding trong chunk dataframe vào vectorstore.
    Collection dùng chung với nhánh streaming nên mỗi dòng ghi thêm shard_id và source = "batch".
    """
    from pymilvus import MilvusClient

    if not vector_store:
        raise ValueError("vector_store must be a Milvus URI or database path.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    # Initialize on the driver before Spark starts inserting partitions.
    print("Checking the sample vector dimension...", flush=True)
    sample = chunk.select("embedding").take(1)
    if not sample:
        print("[index_chunk] No chunks to write.", flush=True)
        return 0
    vector = sample[0]["embedding"]
    if vector is None or len(vector) == 0:
        raise ValueError("embedding must be a non-empty vector.")
    dimension = len(vector)
    if dimension != EMBEDDING_DIM:
        raise ValueError(f"Chunks have {dimension}-dim embeddings; the shared collection expects {EMBEDDING_DIM}.")

    print(f"[index_chunk] Connecting to Milvus to check collection {collection_name} (dim={dimension})...", flush=True)
    client = MilvusClient(uri=vector_store)
    try:
        # Tạo collection theo schema chung nếu chưa có; đã có thì kiểm tra schema (khoá chính, các trường, số chiều).
        ensure_collection(client, collection_name)
    finally:
        client.close()

    status_schema = StructType([StructField("inserted_count", LongType(), False)])

    def insert_partition(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        inserted_in_partition = 0
        pending = []
        client = MilvusClient(uri=vector_store)

        def flush_pending() -> int:
            result = client.upsert(collection_name=collection_name, data=pending)
            pending.clear()
            return result["upsert_count"]

        try:
            for pdf in iterator:
                for record in pdf.to_dict(orient="records"):
                    pending.append(record)
                    if len(pending) == batch_size:
                        inserted_in_partition += flush_pending()

            if pending:
                inserted_in_partition += flush_pending()
        finally:
            client.close()

        print(f"Vectors written to Milvus from this partition: {inserted_in_partition}", flush=True)
        yield pd.DataFrame({"inserted_count": [inserted_in_partition]})

    keyed_chunks = (
        chunk.withColumn("chunk_id", concat_ws(":", "article_id", "revision_id", "chunk_index"))
        .withColumn("shard_id", floor(col("article_id") / SHARD_RANGE_SIZE).cast("int"))
        .withColumn("source", lit(SOURCE_BATCH))
        .select(*MILVUS_FIELDS)
    )
    result_df = keyed_chunks.mapInPandas(insert_partition, schema=status_schema)
    print(f"[index_chunk] Writing partitions to {collection_name}...", flush=True)
    total_inserted = result_df.agg({"inserted_count": "sum"}).collect()[0][0]

    print(f"[index_chunk] Finished writing vectors. Total: {total_inserted or 0}", flush=True)
    return total_inserted or 0


def validate_chunk(chunk: DataFrame):
    """Kiểm tra định dạng id của chunk trước khi index."""
    if chunk is None:
        raise ValueError("Chunk DataFrame must not be None.")

    required_columns = {"article_id", "revision_id", "chunk_index", "content",}
    missing_columns = required_columns - set(chunk.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    invalid_rows = chunk.filter(
        col("article_id").isNull()
        | col("revision_id").isNull()
        | col("chunk_index").isNull()
        | (col("chunk_index") < 0)
        | col("content").isNull()
        | (length(trim(col("content"))) == 0)
    )

    if invalid_rows.limit(1).count() > 0:
        raise ValueError("Found a chunk with a null ID, negative chunk_index, or empty content.")

    duplicate_keys = (
        chunk.groupBy("article_id", "revision_id", "chunk_index")
        .count()
        .filter(col("count") > 1)
    )

    if duplicate_keys.limit(1).count() > 0:
        raise ValueError("Duplicate (article_id, revision_id, chunk_index) key.")

def create_delta_lake_table(dataframe: DataFrame, save_path: str) -> None:
    # Chỉ tự tạo thư mục khi ghi ra đường dẫn local. Với URI như s3a://lakehouse/batch/articles, Path làm hỏng URI
    # (thành "s3a:/lakehouse/...") và tạo thư mục rác "s3a:" ở thư mục hiện tại; Spark tự tạo đường dẫn khi ghi.
    if "://" not in save_path:
        Path(save_path).mkdir(parents=True, exist_ok=True)
    dataframe.write.format("delta").mode("overwrite").save(save_path)
