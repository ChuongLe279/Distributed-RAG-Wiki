from pathlib import Path
import logging
import os
import sys
from pyspark.sql import DataFrame

# Allow direct execution from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from offline import tasks
from offline.common import CommonPipeline
from embedding_config import EMBEDDING_MODEL


class PrefillPipeline(CommonPipeline):
    """Nạp dữ liệu Wikipedia vào pipeline từ DataFrame hoặc XML dump."""

    @staticmethod
    def load_xml_and_create_dataframe(xml: str) -> DataFrame:
        return tasks.create_article_dataframe(xml)

    @classmethod
    def from_xml(cls, xml_path: str, model_name: str = EMBEDDING_MODEL, *, embedding_batch_size: int = 32, **storage_options: str) -> "PrefillPipeline":
        """Tạo pipeline từ XML với cấu hình lưu trữ của CommonPipeline."""
        """Theo w3s thì cls: refer to class itself"""
        print(f"Create dataframe articles.")
        article = cls.load_xml_and_create_dataframe(xml_path)
        return cls(article=article, model_name=model_name, embedding_batch_size=embedding_batch_size, **storage_options)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_XML = ROOT / "data/raw/prefilling/enwiki-latest-pages-articles-multistream1.xml-p1p41242"


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Load a Wikipedia XML dump into Delta and Milvus.")
    parser.add_argument("xml_path", nargs="?", type=Path, default=DEFAULT_XML)
    xml_path = parser.parse_args().xml_path.resolve()
    if not xml_path.is_file():
        parser.error(f"XML dump not found: {xml_path}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])

    # Spark forwards worker logs as raw UTF-8 bytes to the driver's console.
    if sys.platform == "win32":
        import atexit
        import ctypes

        console = ctypes.windll.kernel32
        previous_code_page = console.GetConsoleOutputCP()
        if previous_code_page and previous_code_page != 65001:
            if console.SetConsoleOutputCP(65001):
                atexit.register(console.SetConsoleOutputCP, previous_code_page)

    from importlib.metadata import version
    from pyspark import SparkConf
    from pyspark.sql import SparkSession

    # Set native paths for both this driver and its local Spark Python workers.
    src_dir = str(ROOT / "src")
    existing_path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (src_dir, existing_path)))

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    embedding_batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "2"))
    if embedding_batch_size < 1:
        raise ValueError("EMBEDDING_BATCH_SIZE must be positive")
    # Each concurrent embedding worker loads its own copy of BGE-M3.
    master = os.environ.get("SPARK_MASTER") or SparkConf().get("spark.master", "local[1]")
    builder = (
        SparkSession.builder.appName("Wikipedia Prefilling")
        .master(master)
        .config("spark.executorEnv.PYTHONIOENCODING", os.environ["PYTHONIOENCODING"])
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", str(min(32, embedding_batch_size)))
        .config("spark.sql.execution.python.udf.maxRecordsPerBatch", "16")
        # Windows Python workers retain this socket timeout while processing large wiki pages.
        .config("spark.python.authenticate.socketTimeout", "600s")
        .config("spark.python.worker.faulthandler.enabled", "true")
        .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.jars.packages", f"io.delta:delta-spark_2.13:{version('delta-spark')}")
    )
    spark = builder.getOrCreate()
    failed = False
    try:
        pipeline = PrefillPipeline.from_xml(
            xml_path=xml_path.as_posix(),
            # Model và collection mặc định lấy từ src/embedding_config.py, dùng chung với streaming và online.
            embedding_batch_size=embedding_batch_size,
            vector_store=os.environ.get("MILVUS_URI", "http://localhost:19530"),
            delta_lake_path=(ROOT / "data/processed/delta").as_posix(),
        )
        pipeline.run()
    except BaseException:
        failed = True
        raise
    finally:
        try:
            spark.stop()
        except Exception:
            if not failed:
                raise
            logging.warning("Could not stop Spark after the prefilling job failed.")


if __name__ == "__main__":
    main()
