"""Xoá dữ liệu của revision cũ sau khi revision mới của bài đã được ghi xong.

Điều kiện xoá luôn là ``revision_id < R``, với R là revision vừa ghi; không xoá toàn bộ dữ liệu của bài.
Nhờ vậy revision mới không bao giờ bị xoá nhầm, kể cả khi sự kiện đến sai thứ tự hoặc job chạy lại.
"""
from collections.abc import Iterable, Sequence
from typing import Any

from common import config

DELETE_FILTER_BATCH = 50


def _pairs(article_revisions: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Gom danh sách (article_id, R): nếu một bài xuất hiện nhiều lần thì giữ R lớn nhất."""
    latest: dict[int, int] = {}
    for article_id, revision_id in article_revisions:
        article_id, revision_id = int(article_id), int(revision_id)
        latest[article_id] = max(revision_id, latest.get(article_id, revision_id))
    return sorted(latest.items())


def delete_parquet_df(spark: Any, revisions_df: Any, paths: Sequence[str]) -> None:
    """Giống delete_parquet, nhưng nhận một DataFrame gồm hai cột article_id và keep_revision.

    Dùng khi danh sách bài quá lớn, không nên tải hết về driver.
    """
    from delta.tables import DeltaTable

    for path in paths:
        if not DeltaTable.isDeltaTable(spark, path):
            continue
        (DeltaTable.forPath(spark, path).alias("t")
         .merge(revisions_df.alias("s"), "t.article_id = s.article_id AND t.revision_id < s.keep_revision")
         .whenMatchedDelete()
         .execute())


def delete_parquet(spark: Any, article_revisions: Iterable[tuple[int, int]], paths: Sequence[str]) -> None:
    """Xoá các chunk thuộc revision cũ hơn R của từng bài trong các bảng chunks (Delta) ở ``paths``.

    Bảng nào chưa tồn tại thì bỏ qua.
    """
    pairs = _pairs(article_revisions)
    if not pairs:
        return
    delete_parquet_df(spark, spark.createDataFrame(pairs, "article_id long, keep_revision long"), paths)


def delete_vectors(client: Any, article_revisions: Iterable[tuple[int, int]], collection: str | None = None) -> None:
    """Xoá các vector thuộc revision cũ hơn R của từng bài trên Milvus. Mỗi lệnh xoá gộp nhiều bài."""
    pairs = _pairs(article_revisions)
    collection = collection or config.MILVUS_COLLECTION
    for start in range(0, len(pairs), DELETE_FILTER_BATCH):
        batch = pairs[start:start + DELETE_FILTER_BATCH]
        expression = " or ".join(
            f"(article_id == {article_id} and revision_id < {revision_id})" for article_id, revision_id in batch
        )
        client.delete(collection_name=collection, filter=expression)
