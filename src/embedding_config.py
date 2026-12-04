"""Cấu hình dùng chung cho batch (src/offline), streaming (src/offline/kafka_producer) và online (src/online).

Cả ba phần dùng một model embedding và một collection Milvus. Nhờ vậy câu hỏi ở phần online tìm được chunk của cả hai nhánh,
và job Silver xoá revision cũ trên đúng collection mà batch đã ghi. Module này chỉ import thư viện chuẩn ở đầu file;
pymilvus, sentence-transformers và numpy được import trong hàm, nên container producer import được mà không cần chúng.
"""
from functools import lru_cache
import os
from typing import Any

# Model embedding: BGE-M3 chạy qua sentence-transformers, ra vector 1024 chiều, chuẩn hoá L2.
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024
# Chunk dài hơn số token này bị cắt khi embed. Chunk 200 từ thường chỉ khoảng 300 token; giới hạn này chặn bộ nhớ của
# tiến trình embed khi gặp chunk bất thường (BGE-M3 mặc định nhận tới 8192 token).
EMBEDDING_MAX_TOKENS = 512

# Chunk: CHUNK_WORDS từ liên tiếp. Văn bản đem embed và lưu vào trường content có dạng "title\n\nchunk".
CHUNK_WORDS = 200
TITLE_SEPARATOR = "\n\n"

# Milvus
MILVUS_COLLECTION = os.environ.get("MILVUS_COLLECTION") or "wiki_chunks_v2"
# Vector đã chuẩn hoá nên COSINE và IP cho cùng thứ hạng; giữ COSINE như phần online đang tìm kiếm.
MILVUS_METRIC = "COSINE"
CONTENT_MAX_BYTES = 65535  # giới hạn byte của trường VARCHAR content
SOURCE_BATCH = "batch"
SOURCE_STREAM = "stream"
# Các trường phải gửi khi ghi một dòng. content_sparse do hàm BM25 của Milvus tự tính từ content, không được gửi.
MILVUS_FIELDS = ("chunk_id", "article_id", "revision_id", "chunk_index", "shard_id", "source", "content", "embedding")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name) or str(default)
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} phải là số nguyên, nhận được {raw!r}.") from error


# Sharding: mỗi shard là một khoảng article_id liên tiếp dài SHARD_RANGE_SIZE.
SHARD_RANGE_SIZE = _env_int("SHARD_RANGE_SIZE", 10_000_000)


def shard_id(article_id: int) -> int:
    """Shard của một bài: article_id // SHARD_RANGE_SIZE."""
    return int(article_id) // SHARD_RANGE_SIZE


def chunk_content(title: str | None, chunk: str) -> str:
    """Văn bản của một chunk khi embed và khi lưu vào Milvus: tiêu đề bài, dòng trống, rồi nội dung chunk."""
    title = (title or "").strip()
    return f"{title}{TITLE_SEPARATOR}{chunk}" if title else chunk


# Embedding

def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> Any:
    """Nạp model một lần cho mỗi tiến trình Python; Spark dùng lại tiến trình worker nên model không nạp lại mỗi lô."""
    # Luôn gọi _load_model với tên model theo vị trí, để get_embedding_model() và get_embedding_model(tên) dùng chung
    # một mục cache, không nạp model lần thứ hai.
    return _load_model(model_name)


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    model.max_seq_length = EMBEDDING_MAX_TOKENS
    return model


def embed_texts(texts: list[str], batch_size: int = 32, model_name: str = EMBEDDING_MODEL) -> Any:
    """Embed danh sách văn bản. Trả về ma trận numpy float32, mỗi hàng là một vector đã chuẩn hoá L2."""
    import numpy as np

    vectors = get_embedding_model(model_name).encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


# Collection Milvus

def build_collection_schema() -> Any:
    """Schema chung của collection.

    Tên trường theo nhánh batch và phần online (chunk_index, content). shard_id, source và cặp content/content_sparse
    (BM25, tìm theo từ khoá) lấy từ nhánh streaming.
    """
    from pymilvus import DataType, Function, FunctionType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("article_id", DataType.INT64)
    schema.add_field("revision_id", DataType.INT64)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("shard_id", DataType.INT32)
    schema.add_field("source", DataType.VARCHAR, max_length=8)
    schema.add_field("content", DataType.VARCHAR, max_length=CONTENT_MAX_BYTES, enable_analyzer=True)
    schema.add_field("content_sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
    schema.add_function(Function(
        name="content_bm25", function_type=FunctionType.BM25,
        input_field_names=["content"], output_field_names=["content_sparse"],
    ))
    return schema


def build_index_params(client: Any) -> Any:
    """AUTOINDEX (COSINE) cho embedding như nhánh batch, INVERTED cho article_id (xoá nhanh theo bài), BM25 cho content."""
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="embedding", index_name="embedding_idx", index_type="AUTOINDEX",
                           metric_type=MILVUS_METRIC)
    index_params.add_index(field_name="article_id", index_name="article_id_idx", index_type="INVERTED")
    index_params.add_index(field_name="content_sparse", index_name="content_bm25_idx",
                           index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    return index_params


def check_collection(client: Any, name: str) -> None:
    """Báo lỗi nếu collection đã có không theo schema chung, ví dụ collection cũ tạo trước khi gộp hai nhánh."""
    description = client.describe_collection(collection_name=name)
    fields = {field["name"]: field for field in description["fields"]}
    primary = next((field for field in description["fields"] if field.get("is_primary")), {})
    problems = []
    if description.get("auto_id") or primary.get("name") != "chunk_id":
        problems.append("khoá chính phải là chunk_id, không auto_id")
    missing = [field for field in MILVUS_FIELDS if field not in fields]
    if missing:
        problems.append(f"thiếu trường {missing}")
    dimension = int(fields.get("embedding", {}).get("params", {}).get("dim", 0))
    if "embedding" in fields and dimension != EMBEDDING_DIM:
        problems.append(f"embedding có {dimension} chiều, {EMBEDDING_MODEL} cần {EMBEDDING_DIM}")
    if problems:
        raise ValueError(
            f"Collection {name} không theo schema chung ({'; '.join(problems)}). "
            "Xoá collection cũ rồi chạy lại để tạo lại, hoặc đặt MILVUS_COLLECTION sang tên khác."
        )


def ensure_collection(client: Any, name: str | None = None) -> str:
    """Tạo collection và các index nếu chưa có (đã có thì kiểm tra schema), rồi nạp vào bộ nhớ để tìm kiếm được."""
    name = name or MILVUS_COLLECTION
    if client.has_collection(name):
        check_collection(client, name)
    else:
        client.create_collection(
            collection_name=name, schema=build_collection_schema(),
            index_params=build_index_params(client), consistency_level="Bounded",
        )
    client.load_collection(name)
    return name
