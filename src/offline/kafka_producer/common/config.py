"""Cấu hình chung của pipeline.

Mỗi giá trị đọc từ biến môi trường; nếu không đặt thì dùng giá trị mặc định. Model embedding, collection Milvus và
cách chia shard lấy từ src/embedding_config.py, module mà nhánh batch và phần online cũng dùng.
"""
import os

import embedding_config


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
# Hai bảng Delta của nhánh batch (CommonPipeline: <delta_lake_path>/articles và /chunks). Để trống thì bỏ qua.
BATCH_ARTICLE_PATH = _env("BATCH_ARTICLE_PATH", "")
BATCH_CHUNK_PATH = _env("BATCH_CHUNK_PATH", "")
GOLD_ARTICLE_PATH = _env("GOLD_ARTICLE_PATH", f"{DELTA_ROOT}/gold/full_article")
GOLD_CHUNK_PATH = _env("GOLD_CHUNK_PATH", f"{DELTA_ROOT}/gold/chunks")
CHECKPOINT_ROOT = _env("CHECKPOINT_ROOT", f"{DELTA_ROOT}/_checkpoints")

# Milvus: collection dùng chung với nhánh batch và phần online (đổi bằng biến MILVUS_COLLECTION).
MILVUS_URI = _env("MILVUS_URI", "http://milvus:19530")
MILVUS_COLLECTION = embedding_config.MILVUS_COLLECTION

# Sharding, chia chunk và embedding
SHARD_RANGE_SIZE = embedding_config.SHARD_RANGE_SIZE
# Mặc định chia như nhánh batch. Đổi CHUNK_WORDS thì chunk streaming sẽ khác độ dài chunk batch trong cùng collection.
CHUNK_WORDS = _env_int("CHUNK_WORDS", embedding_config.CHUNK_WORDS)
# Số chunk embed mỗi lượt. Lô càng lớn thì tiến trình embed càng tốn RAM.
ENCODER_BATCH = _env_int("ENCODER_BATCH", 8)

# Số core Spark của từng job; src/scripts/autotune.py ghi các giá trị này vào .env theo số CPU của Docker. Silver chạy
# thành một executor với spark.task.cpus = SILVER_CORES: mỗi lúc chỉ một task, nên executor chỉ nạp một bản bge-m3 và
# torch embed bằng đủ SILVER_CORES luồng.
SILVER_CORES = _env_int("SILVER_CORES", 2)
WORKERS_CORES = _env_int("WORKERS_CORES", 1)
AGGREGATOR_CORES = _env_int("AGGREGATOR_CORES", 1)
# Số luồng embed khi encode() chạy ngoài task Spark. Trong task Spark, số luồng là số CPU Spark cấp cho task.
EMBED_THREADS = _env_int("EMBED_THREADS", 1)

# Producer ở chế độ --live (nghe trực tiếp từ Wikipedia)
WIKI_EVENTSTREAMS_URL = _env(
    "WIKI_EVENTSTREAMS_URL",
    "https://stream.wikimedia.org/v2/stream/mediawiki.page-create,mediawiki.revision-create",
)
WIKI_API_URL = _env("WIKI_API_URL", "https://en.wikipedia.org/w/api.php")
# Email hoặc URL liên hệ, gửi kèm trong User-Agent theo yêu cầu của Wikimedia. Bắt buộc ở chế độ --live.
WIKI_CONTACT = _env("WIKI_CONTACT", "")
WIKI_API_RATE = float(_env("WIKI_API_RATE", "1.0"))  # số lần gọi API Wikipedia tối đa mỗi giây


shard_id = embedding_config.shard_id


# Silver
# Revision mới nhất đã xử lý của từng bài, kể cả bài bị loại; job Silver dùng để bỏ qua revision cũ đến sau.
SILVER_STATE_PATH = _env("SILVER_STATE_PATH", f"{DELTA_ROOT}/silver/_article_state")
# Cho job Silver xoá chunk cũ trong gold/chunks. Mặc định tắt: hai job cùng ghi một bảng Delta trên S3/MinIO có thể
# mất dữ liệu, nên chỉ aggregator ghi Gold.
SILVER_DELETES_GOLD = _env("SILVER_DELETES_GOLD", "false").lower() in ("1", "true", "yes")


# Aggregate
# Đổi tên cột của bảng batch, dạng JSON {"tên trong bảng batch": "tên chuẩn"}. Cột của CommonPipeline đã tự đổi.
BATCH_COLUMN_MAP: dict[str, str] = __import__("json").loads(_env("BATCH_COLUMN_MAP", "{}"))
VACUUM_RETENTION_HOURS = _env_int("VACUUM_RETENTION_HOURS", 168)
