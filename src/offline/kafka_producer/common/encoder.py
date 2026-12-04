"""Embed chunk của nhánh streaming bằng đúng model và cách embed của nhánh batch (src/embedding_config.py).

Mỗi chunk được embed ở dạng "title\\n\\npassage" giống chunk của nhánh batch. Kết quả là vector 1024 chiều đã chuẩn hoá L2,
nên phần online tìm được chunk streaming bằng cùng truy vấn COSINE như chunk batch.
"""
from collections.abc import Sequence
from typing import Any

import embedding_config
from common import config

# Số luồng torch đang đặt trong tiến trình này (0: chưa đặt).
_threads = 0


def chunk_texts(titles: Sequence[str], passages: Sequence[str]) -> list[str]:
    """Ghép tiêu đề với passage thành văn bản đem embed và lưu vào trường content của Milvus."""
    if len(titles) != len(passages):
        raise ValueError("titles và passages phải cùng độ dài.")
    return [embedding_config.chunk_content(title, passage) for title, passage in zip(titles, passages)]


def embed_threads() -> int:
    """Số luồng torch cho lần embed này.

    Trong task Spark là số CPU Spark cấp cho task (spark.task.cpus), để Silver dùng đúng số core được chia và các job
    khác không bị tranh CPU. Ngoài Spark thì lấy EMBED_THREADS, mặc định 1.
    """
    try:
        from pyspark import TaskContext
    except ImportError:
        context = None
    else:
        context = TaskContext.get()
    if context is not None and context.cpus() > 0:
        return context.cpus()
    return max(1, config.EMBED_THREADS)


def encode(texts: Sequence[str], batch_size: int | None = None) -> Any:
    """Embed các văn bản đã ghép bằng chunk_texts. Trả về ma trận float32, mỗi hàng một vector đã chuẩn hoá."""
    global _threads
    threads = embed_threads()
    # Spark dùng lại tiến trình Python cho nhiều task, nên chỉ gọi torch khi số luồng đổi.
    if threads != _threads:
        import torch

        torch.set_num_threads(threads)
        _threads = threads
    # Model nạp một lần cho mỗi tiến trình (lru_cache trong embedding_config); Spark dùng lại tiến trình Python.
    return embedding_config.embed_texts(list(texts), batch_size or config.ENCODER_BATCH)
