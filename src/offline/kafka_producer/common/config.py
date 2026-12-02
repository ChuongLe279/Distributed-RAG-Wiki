"""Cấu hình chung của pipeline.

Mỗi giá trị đọc từ biến môi trường; nếu không đặt thì dùng giá trị mặc định.
"""
import os


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} phải là số nguyên, nhận được {raw!r}.") from error


# Kafka
KAFKA_BOOTSTRAP = _env("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC_NEW = _env("TOPIC_NEW", "new_article")
TOPIC_UPDATED = _env("TOPIC_UPDATED", "updated_article")
TOPIC_DLQ = _env("TOPIC_DLQ", "article_dlq")
# Kích thước message tối đa. Wikitext của bài dài có thể vượt mức 1 MB mặc định của Kafka.
KAFKA_MAX_MESSAGE_BYTES = _env_int("KAFKA_MAX_MESSAGE_BYTES", 8 * 1024 * 1024)

# Delta Lake
DELTA_ROOT = _env("DELTA_ROOT", "s3a://lakehouse").rstrip("/")
BRONZE_PATH = _env("BRONZE_PATH", f"{DELTA_ROOT}/bronze/articles")
SILVER_ARTICLE_PATH = _env("SILVER_ARTICLE_PATH", f"{DELTA_ROOT}/silver/full_article")
SILVER_CHUNK_PATH = _env("SILVER_CHUNK_PATH", f"{DELTA_ROOT}/silver/chunks")
# Đường dẫn hai bảng Delta của nhánh batch (nhánh xử lý bài cũ). Để trống nếu nhánh batch chưa có dữ liệu.
# Với CommonPipeline (src/offline/common.py) là <delta_lake_path>/articles và <delta_lake_path>/chunks.
BATCH_ARTICLE_PATH = _env("BATCH_ARTICLE_PATH", "")
BATCH_CHUNK_PATH = _env("BATCH_CHUNK_PATH", "")
GOLD_ARTICLE_PATH = _env("GOLD_ARTICLE_PATH", f"{DELTA_ROOT}/gold/full_article")
GOLD_CHUNK_PATH = _env("GOLD_CHUNK_PATH", f"{DELTA_ROOT}/gold/chunks")
CHECKPOINT_ROOT = _env("CHECKPOINT_ROOT", f"{DELTA_ROOT}/_checkpoints")

# Milvus
MILVUS_URI = _env("MILVUS_URI", "http://milvus:19530")
MILVUS_COLLECTION = _env("MILVUS_COLLECTION", "wiki_passages")

# Sharding, chia chunk và embedding
SHARD_RANGE_SIZE = _env_int("SHARD_RANGE_SIZE", 10_000_000)
CHUNK_WORDS = _env_int("CHUNK_WORDS", 100)
ENCODER_MAX_LEN = _env_int("ENCODER_MAX_LEN", 256)
ENCODER_BATCH = _env_int("ENCODER_BATCH", 32)

# Producer ở chế độ --live (nghe trực tiếp từ Wikipedia)
WIKI_EVENTSTREAMS_URL = _env(
    "WIKI_EVENTSTREAMS_URL",
    "https://stream.wikimedia.org/v2/stream/mediawiki.page-create,mediawiki.revision-create",
)
WIKI_API_URL = _env("WIKI_API_URL", "https://en.wikipedia.org/w/api.php")
# Email hoặc URL liên hệ, gửi kèm trong User-Agent theo yêu cầu của Wikimedia. Bắt buộc ở chế độ --live.
WIKI_CONTACT = _env("WIKI_CONTACT", "")
WIKI_API_RATE = float(_env("WIKI_API_RATE", "1.0"))  # số lần gọi API Wikipedia tối đa mỗi giây


def shard_id(article_id: int) -> int:
    """Tính shard của một bài: article_id // SHARD_RANGE_SIZE. Mỗi shard chứa một khoảng article_id liên tiếp."""
    return int(article_id) // SHARD_RANGE_SIZE


# Silver
# Bảng ghi lại revision mới nhất đã xử lý xong của từng bài, kể cả bài bị loại (redirect, trang định hướng).
# Job Silver dùng bảng này để bỏ qua một revision cũ hơn nếu nó đến sau.
SILVER_STATE_PATH = _env("SILVER_STATE_PATH", f"{DELTA_ROOT}/silver/_article_state")
# Có cho job Silver xoá chunk cũ trong gold/chunks hay không. Mặc định là không: Delta trên S3/MinIO có thể
# mất dữ liệu khi hai job Spark cùng ghi một bảng, nên chỉ aggregator được ghi vào các bảng Gold.
SILVER_DELETES_GOLD = _env("SILVER_DELETES_GOLD", "false").lower() in ("1", "true", "yes")


# Aggregate
# Nếu bảng batch dùng tên cột khác, khai báo cách đổi tên qua biến môi trường này, dạng JSON:
# {"tên cột trong bảng batch": "tên chuẩn"}. Tên cột của CommonPipeline thì aggregator tự đổi, không cần khai báo.
BATCH_COLUMN_MAP: dict[str, str] = __import__("json").loads(_env("BATCH_COLUMN_MAP", "{}"))
VACUUM_RETENTION_HOURS = _env_int("VACUUM_RETENTION_HOURS", 168)
