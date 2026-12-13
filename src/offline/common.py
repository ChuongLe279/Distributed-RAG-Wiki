from dataclasses import dataclass
import logging
from pyspark import StorageLevel
from pyspark.sql import DataFrame, Observation
from pyspark.sql.functions import count
import offline.tasks as tasks
from embedding_config import CHUNK_WORDS, EMBEDDING_MODEL, MILVUS_COLLECTION


@dataclass
class CommonPipeline:
    """
    Quy trình nó như sau:
    1. Làm sạch nội dung của content và chia content thành nhiều chunks có dạng (article_id, revision_id, chunk_index, content)
    2. Các chunks sẽ được embed và tạo thành vectorstore.
    3. Content sẽ được chuyển thành delta lake.
    4. Delta lake và vector store sẽ được phân tán vào 2 máy thông qua các node docker.
    """    
    article: DataFrame
    # Model và collection dùng chung với nhánh streaming và phần online (src/embedding_config.py).
    model_name: str = EMBEDDING_MODEL
    collection_name: str = MILVUS_COLLECTION
    vector_store: str = ""
    delta_lake_path: str = ""
    embedding_batch_size: int = 32

    def clean_article(self) -> DataFrame:
        """Làm sạch article.
        Note: hiện tại thì t thấy cũng chả cần làm sạch gì.
        """
        return self.article

    def split_article_into_chunks(self, article: DataFrame) -> DataFrame:
        """Chia article thành chunk CHUNK_WORDS (200) chữ, cùng độ dài với chunk của nhánh streaming."""
        return tasks.create_chunk_dataframe(article, chunk_size=CHUNK_WORDS)
    
    def validate_chunk(self, chunk: DataFrame):
        """Kiểm tra định dạng của chunk trước khi embed."""
        tasks.validate_chunk(chunk)

    def embed_chunk(self, chunk: DataFrame) -> DataFrame:
        """Embed chunk."""
        return tasks.embed_chunks(
            chunk,
            model_name=self.model_name,
            batch_size=self.embedding_batch_size,
        )

    def index_chunk(self, chunk: DataFrame) -> int:
        """Nhét chunk vào vector store."""
        return tasks.index_chunk(
            chunk,
            vector_store=self.vector_store,
            collection_name=self.collection_name,
            batch_size=1000,
        )

    def create_delta_lake_table(self, article: DataFrame, chunk: DataFrame) -> None:
        """Tạo bảng delta table cho cả article và chunk."""
        # Ghép chuỗi thay vì dùng Path: Path biến "s3a://lakehouse" thành "s3a:/lakehouse", Spark không ghi được.
        base_path = self.delta_lake_path.rstrip("/")
        for table_name, frame in (("articles", article), ("chunks", chunk)):
            metrics = Observation()
            rows_to_write = frame.observe(metrics, count("*").alias("rows"))
            tasks.create_delta_lake_table(rows_to_write, f"{base_path}/{table_name}")
            print(f"Table {table_name}: {metrics.get['rows']:,} rows, {len(frame.columns)} columns", flush=True)

    def run(self):
        persisted_frames = []
        failed = False
        try:
            # Keep large article and chunk caches off the JVM heap while Python UDFs are running.
            print(f"Clean article")
            clean_article = self.clean_article().persist(StorageLevel.DISK_ONLY)
            persisted_frames.append(clean_article)
            print(f"Split article into chunk and create chunk dataframe")
            chunk_df = self.split_article_into_chunks(clean_article).persist(
                StorageLevel.DISK_ONLY
            )
            persisted_frames.append(chunk_df)
            print(f"Validate chunk dataframe")
            self.validate_chunk(chunk_df)
            print(f"Embed chunk to create vector embedding.")
            # Keep embeddings for both Milvus actions and the chunks table write.
            embedded_chunk_df = self.embed_chunk(chunk_df).persist(
                StorageLevel.DISK_ONLY
            )
            persisted_frames.append(embedded_chunk_df)
            print(f"Place chunk's vector embedding into vector store.")
            total_index = self.index_chunk(embedded_chunk_df)
            print(f"Total index = {total_index}")
            print(f"Create delta lake table for article and chunk.")
            self.create_delta_lake_table(clean_article, embedded_chunk_df)
        except BaseException:
            failed = True
            raise
        finally:
            for dataframe in reversed(persisted_frames):
                try:
                    dataframe.unpersist()
                except Exception:
                    if not failed:
                        raise
                    logging.warning("Could not release a Spark cache after the prefilling job failed.")

if __name__ == "__main__":
    pass
