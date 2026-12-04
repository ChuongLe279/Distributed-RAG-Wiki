"""Định nghĩa cấu trúc dữ liệu dùng chung cho cả pipeline: message Kafka và bảng Delta.

Schema của collection Milvus nằm ở src/embedding_config.py vì nhánh batch cũng ghi vào collection đó.
"""
from datetime import datetime
from typing import Any

EVENT_TYPES = ("NEW", "UPDATED")
INT64_MAX = 2**63 - 1

# Các trường bắt buộc của một message Kafka và kiểu dữ liệu của từng trường.
KAFKA_MESSAGE_FIELDS: dict[str, type] = {
    "article_id": int,
    "revision_id": int,
    "title": str,
    "raw_wikitext": str,
    "event_type": str,
    "event_time": str,
    "source": str,
}

FULL_ARTICLE_COLUMNS = [
    "article_id", "revision_id", "title", "clean_text", "n_words", "n_chunks",
    "updated_at", "source", "shard_id",
]
CHUNK_COLUMNS = [
    "chunk_id", "article_id", "revision_id", "chunk_idx", "title", "passage",
    "n_words", "source", "shard_id",
]


def make_chunk_id(article_id: int, revision_id: int, chunk_idx: int) -> str:
    """Tạo chunk_id dạng article_id:revision_id:chunk_idx; chạy lại vẫn ra cùng ID nên không sinh chunk trùng."""
    return f"{int(article_id)}:{int(revision_id)}:{int(chunk_idx)}"


def _is_int64(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value <= INT64_MAX


def validate_message(message: Any) -> str | None:
    """Kiểm tra một message Kafka. Trả về None nếu hợp lệ, hoặc một chuỗi mô tả lỗi."""
    if not isinstance(message, dict):
        return "message không phải JSON object"
    for field, kind in KAFKA_MESSAGE_FIELDS.items():
        if field not in message or message[field] is None:
            return f"thiếu trường {field}"
        if kind is int:
            if not _is_int64(message[field]):
                return f"{field} phải là số nguyên dương int64"
        elif not isinstance(message[field], str):
            return f"{field} phải là chuỗi"
    if not message["title"].strip():
        return "title rỗng"
    if message["event_type"] not in EVENT_TYPES:
        return f"event_type không hợp lệ: {message['event_type']!r}"
    try:
        parsed = datetime.fromisoformat(message["event_time"].replace("Z", "+00:00"))
    except ValueError:
        return f"event_time không phải ISO-8601: {message['event_time']!r}"
    if parsed.tzinfo is None:
        return "event_time thiếu múi giờ"
    return None
