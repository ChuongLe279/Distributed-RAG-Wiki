"""Embed chunk của nhánh streaming bằng đúng model và cách embed của nhánh batch (src/embedding_config.py).

Mỗi chunk được embed ở dạng "title\\n\\npassage" giống chunk của nhánh batch. Kết quả là vector 1024 chiều đã chuẩn hoá L2,
nên phần online tìm được chunk streaming bằng cùng truy vấn COSINE như chunk batch.
"""
from collections.abc import Sequence
from typing import Any

import embedding_config
from common import config

# Số luồng CPU torch được dùng trong mỗi tiến trình embed, để các job Spark chạy cùng lúc không tranh nhau CPU.
TORCH_THREADS = 2

_threads_limited = False


def chunk_texts(titles: Sequence[str], passages: Sequence[str]) -> list[str]:
    """Ghép tiêu đề với passage thành văn bản đem embed và lưu vào trường content của Milvus."""
    if len(titles) != len(passages):
        raise ValueError("titles và passages phải cùng độ dài.")
    return [embedding_config.chunk_content(title, passage) for title, passage in zip(titles, passages)]


def encode(texts: Sequence[str], batch_size: int | None = None) -> Any:
    """Embed các văn bản đã ghép bằng chunk_texts. Trả về ma trận float32, mỗi hàng một vector đã chuẩn hoá."""
    global _threads_limited
    if not _threads_limited:
        import torch

        torch.set_num_threads(TORCH_THREADS)
        _threads_limited = True
    # Model nạp một lần cho mỗi tiến trình (lru_cache trong embedding_config); Spark dùng lại tiến trình Python.
    return embedding_config.embed_texts(list(texts), batch_size or config.ENCODER_BATCH)
