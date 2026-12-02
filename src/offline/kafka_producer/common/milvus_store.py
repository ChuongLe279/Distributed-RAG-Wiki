"""Các hàm làm việc với collection Milvus wiki_passages."""
from typing import Any

from common import config
from common.schemas import MILVUS_PASSAGE_MAX_BYTES, build_milvus_index_params, build_milvus_schema

UPSERT_BATCH = 200


_CLIENTS: dict[str, Any] = {}


def get_client(uri: str | None = None) -> Any:
    """Trả về client Milvus dùng chung của tiến trình hiện tại.

    Các MilvusClient trỏ cùng địa chỉ dùng chung một kết nối, nên đóng một client sẽ làm hỏng các client còn lại.
    Vì vậy mỗi tiến trình chỉ tạo một client và giữ nó đến khi tiến trình kết thúc.
    """
    from pymilvus import MilvusClient

    uri = uri or config.MILVUS_URI
    if uri not in _CLIENTS:
        _CLIENTS[uri] = MilvusClient(uri=uri)
    return _CLIENTS[uri]


def ensure_collection(client: Any, name: str | None = None) -> str:
    """Tạo collection và các index nếu chưa có, rồi nạp collection vào bộ nhớ để sẵn sàng tìm kiếm."""
    name = name or config.MILVUS_COLLECTION
    if not client.has_collection(name):
        client.create_collection(
            collection_name=name, schema=build_milvus_schema(),
            index_params=build_milvus_index_params(client), consistency_level="Bounded",
        )
    client.load_collection(name)
    return name


def truncate_utf8(text: str, max_bytes: int = MILVUS_PASSAGE_MAX_BYTES) -> str:
    """Cắt bớt chuỗi nếu nó dài hơn số byte mà trường VARCHAR của Milvus cho phép (không cắt giữa một ký tự)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def upsert_rows(client: Any, rows: list[dict[str, Any]], name: str | None = None) -> int:
    """Ghi các dòng vào Milvus theo từng lô.

    Dòng có chunk_id đã tồn tại thì bị ghi đè, nên chạy lại không sinh dòng trùng.
    """
    name = name or config.MILVUS_COLLECTION
    for start in range(0, len(rows), UPSERT_BATCH):
        client.upsert(collection_name=name, data=rows[start:start + UPSERT_BATCH])
    return len(rows)


def count_entities(client: Any, filter: str = "", name: str | None = None) -> int:
    """Đếm số dòng hiện có trong collection (không tính dòng đã xoá), có thể kèm điều kiện lọc.

    Đọc với consistency "Strong" để thấy cả dữ liệu vừa ghi.
    """
    result = client.query(
        collection_name=name or config.MILVUS_COLLECTION, filter=filter,
        output_fields=["count(*)"], consistency_level="Strong",
    )
    return int(result[0]["count(*)"])
