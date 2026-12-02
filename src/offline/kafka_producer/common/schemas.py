"""Định nghĩa cấu trúc dữ liệu dùng chung cho cả pipeline: message Kafka, bảng Delta và collection Milvus."""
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

EMBEDDING_DIM = 768
MILVUS_METRIC = "IP"


def make_chunk_id(article_id: int, revision_id: int, chunk_idx: int) -> str:
    """Tạo chunk_id từ article_id, revision_id và số thứ tự chunk.

    Cùng đầu vào luôn cho cùng một ID, nên chạy lại pipeline không tạo ra chunk trùng.
    """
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


# Milvus

MILVUS_PASSAGE_MAX_BYTES = 8192
HNSW_PARAMS = {"M": 16, "efConstruction": 200}


def build_milvus_schema():
    """Tạo schema cho collection wiki_passages: vector DPR, văn bản passage và vector BM25 (để tìm theo từ khoá)."""
    from pymilvus import DataType, Function, FunctionType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("article_id", DataType.INT64)
    schema.add_field("revision_id", DataType.INT64)
    schema.add_field("shard_id", DataType.INT32)
    schema.add_field("source", DataType.VARCHAR, max_length=8)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
    schema.add_field("passage", DataType.VARCHAR, max_length=MILVUS_PASSAGE_MAX_BYTES, enable_analyzer=True)
    schema.add_field("passage_sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(
        name="passage_bm25", function_type=FunctionType.BM25,
        input_field_names=["passage"], output_field_names=["passage_sparse"],
    ))
    return schema


def build_milvus_index_params(client):
    """Khai báo index: HNSW (metric IP) cho embedding, INVERTED cho article_id (để xoá nhanh theo bài),
    BM25 cho passage_sparse.
    """
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="embedding", index_name="embedding_hnsw", index_type="HNSW",
                           metric_type=MILVUS_METRIC, params=HNSW_PARAMS)
    index_params.add_index(field_name="article_id", index_name="article_id_idx", index_type="INVERTED")
    index_params.add_index(field_name="passage_sparse", index_name="passage_bm25_idx",
                           index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    return index_params
