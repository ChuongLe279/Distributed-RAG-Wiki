from pathlib import Path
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
