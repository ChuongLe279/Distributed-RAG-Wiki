"""Hệ thống đo lường (metrics) cho pipeline Distributed RAG (Offline Batch/Streaming & Online Retrieval)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import math
import re
import string
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _to_epoch_seconds(value: datetime | str | int | float) -> float:
    if isinstance(value, bool):
        raise TypeError("Timestamp không được là kiểu bool.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(value, str):
        text = value.strip()
        dt = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
    raise TypeError(f"Không hỗ trợ kiểu timestamp: {type(value).__name__}")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold().translate(_PUNCT_TABLE)).strip()


def _tokenize(text: str) -> list[str]:
    norm = _normalize_text(text)
    return norm.split(" ") if norm else []


def _non_negative(values: Sequence[float], name: str) -> list[float]:
    cleaned = [float(v) for v in values]
    if any(v < 0.0 or math.isnan(v) for v in cleaned):
        raise ValueError(f"{name} không được âm hoặc NaN.")
    return cleaned


@dataclass
class metrics:
    """
    Cần đo các độ đo sau đây:
        1. Processing Throughput: Số bài viết được xử lý trong một đơn vị thời gian (Articles/s).
        2. Update Latency: Thời gian từ khi bài viết được tạo mới hoặc chỉnh sửa trên Wikipedia đến khi dữ liệu tương ứng được cập nhật vào chỉ mục (s).
        3. Data Freshness: Độ trễ giữa phiên bản dữ liệu hiện tại trong hệ thống và phiên bản mới nhất trên Wikipedia (s).
        4. Speedup: Tỷ lệ tăng tốc độ xử lý khi sử dụng nhiều node so với một node (lần).
        5. Parallel Efficiency: Mức độ hiệu quả trong việc sử dụng tài nguyên tính toán của các node trong hệ thống phân tán (%).
        6. Retrieval Latency: Thời gian từ khi nhận câu truy vấn đến khi trả về các đoạn văn bản liên quan (ms).
        7. Recall/Precision/Accuracy: Chất lượng câu trả lời.
        8. End-to-End Latency: Tổng thời gian từ khi hệ thống nhận câu hỏi của người dùng đến khi hoàn thành việc sinh câu trả lời (s).
        9. Update Success Rate: Tỷ lệ bài viết được cập nhật thành công.
        10. Load Balance: Mức độ cân bằng khối lượng công việc giữa các node.
    """

    processed_articles: int = 0
    processing_time_s: float = 0.0
    update_latencies_s: list[float] = field(default_factory=list)
    freshness_lags_s: list[float] = field(default_factory=list)
    single_node_time_s: float = 0.0
    multi_node_time_s: float = 0.0
    num_nodes: int = 1
    retrieval_latencies_ms: list[float] = field(default_factory=list)
    e2e_latencies_s: list[float] = field(default_factory=list)
    predicted_answers: list[str] = field(default_factory=list)
    reference_answers: list[str] = field(default_factory=list)
    retrieved_ids: list[list[Any]] = field(default_factory=list)
    relevant_ids: list[list[Any]] = field(default_factory=list)
    succeeded_updates: int = 0
    total_updates: int = 0
    node_loads: list[float] = field(default_factory=list)

    @contextmanager
    def measure_processing(self, num_articles: int):
        if num_articles < 0:
            raise ValueError("num_articles không được âm.")
        start = time.perf_counter()
        try:
            yield
        finally:
            self.processed_articles += int(num_articles)
            self.processing_time_s += time.perf_counter() - start

    @contextmanager
    def measure_retrieval(self):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.retrieval_latencies_ms.append((time.perf_counter() - start) * 1000.0)

    @contextmanager
    def measure_end_to_end(self):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.e2e_latencies_s.append(time.perf_counter() - start)

    def processing_throughput(self, num_articles: int | None = None, elapsed_seconds: float | None = None) -> float:
        articles = self.processed_articles if num_articles is None else int(num_articles)
        elapsed = self.processing_time_s if elapsed_seconds is None else float(elapsed_seconds)
        if articles < 0 or elapsed < 0.0:
            raise ValueError("num_articles và elapsed_seconds không được âm.")
        if elapsed == 0.0:
            if articles == 0:
                return 0.0
            raise ValueError("elapsed_seconds phải > 0 khi num_articles > 0.")
        return articles / elapsed

    def update_latency(
        self,
        latencies_s: Sequence[float] | None = None,
        *,
        event_times: Sequence[datetime | str | int | float] | None = None,
        indexed_times: Sequence[datetime | str | int | float] | None = None,
    ) -> float:
        if event_times is not None or indexed_times is not None:
            if event_times is None or indexed_times is None or len(event_times) != len(indexed_times):
                raise ValueError("event_times và indexed_times phải cùng độ dài.")
            samples = [max(0.0, _to_epoch_seconds(t2) - _to_epoch_seconds(t1)) for t1, t2 in zip(event_times, indexed_times)]
        else:
            samples = _non_negative(self.update_latencies_s if latencies_s is None else latencies_s, "update_latencies_s")
        return sum(samples) / len(samples) if samples else 0.0

    def data_freshness(
        self,
        lags_s: Sequence[float] | None = None,
        *,
        local_times: Sequence[datetime | str | int | float] | None = None,
        latest_wiki_times: Sequence[datetime | str | int | float] | None = None,
    ) -> float:
        if local_times is not None or latest_wiki_times is not None:
            if local_times is None or latest_wiki_times is None or len(local_times) != len(latest_wiki_times):
                raise ValueError("local_times và latest_wiki_times phải cùng độ dài.")
            samples = [max(0.0, _to_epoch_seconds(w) - _to_epoch_seconds(l)) for l, w in zip(local_times, latest_wiki_times)]
        else:
            samples = _non_negative(self.freshness_lags_s if lags_s is None else lags_s, "freshness_lags_s")
        return sum(samples) / len(samples) if samples else 0.0

    def speedup(self, single_node_time_s: float | None = None, multi_node_time_s: float | None = None) -> float:
        t1 = self.single_node_time_s if single_node_time_s is None else float(single_node_time_s)
        tp = self.multi_node_time_s if multi_node_time_s is None else float(multi_node_time_s)
        if t1 < 0.0 or tp < 0.0:
            raise ValueError("Thời gian chạy không được âm.")
        if tp == 0.0:
            if t1 == 0.0:
                return 0.0
            raise ValueError("multi_node_time_s phải > 0 khi single_node_time_s > 0.")
        return t1 / tp

    def parallel_efficiency(
        self,
        num_nodes: int | None = None,
        single_node_time_s: float | None = None,
        multi_node_time_s: float | None = None,
        *,
        speedup_value: float | None = None,
    ) -> float:
        nodes = self.num_nodes if num_nodes is None else int(num_nodes)
        if nodes < 1:
            raise ValueError("num_nodes phải >= 1.")
        s = self.speedup(single_node_time_s, multi_node_time_s) if speedup_value is None else float(speedup_value)
        if s < 0.0:
            raise ValueError("speedup_value không được âm.")
        return (s / nodes) * 100.0

    def retrieval_latency(self, latencies_ms: Sequence[float] | None = None) -> float:
        samples = _non_negative(self.retrieval_latencies_ms if latencies_ms is None else latencies_ms, "retrieval_latencies_ms")
        return sum(samples) / len(samples) if samples else 0.0

    def _resolve_quality_inputs(
        self,
        predicted_answers: Sequence[str] | None,
        reference_answers: Sequence[str] | None,
        retrieved_ids: Sequence[Sequence[Any]] | None,
        relevant_ids: Sequence[Sequence[Any]] | None,
    ) -> tuple[str, Sequence[Any], Sequence[Any]]:
        for mode, left, right in (
            ("ids", retrieved_ids, relevant_ids),
            ("answers", predicted_answers, reference_answers),
        ):
            if left is not None or right is not None:
                if left is None or right is None or len(left) != len(right):
                    raise ValueError("Hai tập đánh giá phải cùng độ dài.")
                return mode, left, right
        if self.predicted_answers or self.reference_answers:
            if len(self.predicted_answers) != len(self.reference_answers):
                raise ValueError("predicted_answers và reference_answers phải cùng độ dài.")
            return "answers", self.predicted_answers, self.reference_answers
        if self.retrieved_ids or self.relevant_ids:
            if len(self.retrieved_ids) != len(self.relevant_ids):
                raise ValueError("retrieved_ids và relevant_ids phải cùng độ dài.")
            return "ids", self.retrieved_ids, self.relevant_ids
        return "empty", (), ()

    def recall(
        self,
        predicted_answers: Sequence[str] | None = None,
        reference_answers: Sequence[str] | None = None,
        *,
        retrieved_ids: Sequence[Sequence[Any]] | None = None,
        relevant_ids: Sequence[Sequence[Any]] | None = None,
    ) -> float:
        mode, preds, refs = self._resolve_quality_inputs(predicted_answers, reference_answers, retrieved_ids, relevant_ids)
        if mode == "empty" or not preds:
            return 0.0
        if mode == "ids":
            scores = [
                (1.0 if not set(ret) else 0.0) if not set(rel) else len(set(ret) & set(rel)) / len(set(rel))
                for ret, rel in zip(preds, refs)
            ]
        else:
            scores = []
            for pred, ref in zip(preds, refs):
                p_tok, r_tok = _tokenize(pred), _tokenize(ref)
                scores.append((1.0 if not p_tok else 0.0) if not r_tok else sum((Counter(p_tok) & Counter(r_tok)).values()) / len(r_tok))
        return sum(scores) / len(scores)

    def precision(
        self,
        predicted_answers: Sequence[str] | None = None,
        reference_answers: Sequence[str] | None = None,
        *,
        retrieved_ids: Sequence[Sequence[Any]] | None = None,
        relevant_ids: Sequence[Sequence[Any]] | None = None,
    ) -> float:
        mode, preds, refs = self._resolve_quality_inputs(predicted_answers, reference_answers, retrieved_ids, relevant_ids)
        if mode == "empty" or not preds:
            return 0.0
        if mode == "ids":
            scores = [
                (1.0 if not set(rel) else 0.0) if not set(ret) else len(set(ret) & set(rel)) / len(set(ret))
                for ret, rel in zip(preds, refs)
            ]
        else:
            scores = []
            for pred, ref in zip(preds, refs):
                p_tok, r_tok = _tokenize(pred), _tokenize(ref)
                scores.append((1.0 if not r_tok else 0.0) if not p_tok else sum((Counter(p_tok) & Counter(r_tok)).values()) / len(p_tok))
        return sum(scores) / len(scores)

    def accuracy(
        self,
        predicted_answers: Sequence[str] | None = None,
        reference_answers: Sequence[str] | None = None,
        *,
        retrieved_ids: Sequence[Sequence[Any]] | None = None,
        relevant_ids: Sequence[Sequence[Any]] | None = None,
        exact_match: bool = False,
    ) -> float:
        mode, preds, refs = self._resolve_quality_inputs(predicted_answers, reference_answers, retrieved_ids, relevant_ids)
        if mode == "empty" or not preds:
            return 0.0
        if mode == "ids":
            hits = sum(1 for ret, rel in zip(preds, refs) if (not set(rel) and not set(ret)) or bool(set(ret) & set(rel)))
        else:
            hits = 0
            for pred, ref in zip(preds, refs):
                np_txt, nr_txt = _normalize_text(pred), _normalize_text(ref)
                if np_txt == nr_txt or (not exact_match and bool(nr_txt) and nr_txt in np_txt):
                    hits += 1
        return hits / len(preds)

    def end_to_end_latency(self, latencies_s: Sequence[float] | None = None) -> float:
        samples = _non_negative(self.e2e_latencies_s if latencies_s is None else latencies_s, "e2e_latencies_s")
        return sum(samples) / len(samples) if samples else 0.0

    def update_success_rate(self, succeeded: int | None = None, total: int | None = None) -> float:
        ok = self.succeeded_updates if succeeded is None else int(succeeded)
        all_count = self.total_updates if total is None else int(total)
        if ok < 0 or all_count < 0 or ok > all_count:
            raise ValueError("Số lượng cập nhật không hợp lệ (0 <= succeeded <= total).")
        return ok / all_count if all_count > 0 else 0.0

    def load_balance(self, node_loads: Sequence[float] | None = None, *, method: str = "mean_over_max") -> float:
        loads = _non_negative(self.node_loads if node_loads is None else node_loads, "node_loads")
        if not loads:
            return 0.0
        peak = max(loads)
        if peak == 0.0:
            return 1.0
        total, n = sum(loads), len(loads)
        if method == "mean_over_max":
            return (total / n) / peak
        if method == "jain":
            return (total * total) / (n * sum(w * w for w in loads))
        raise ValueError(f"Phương pháp load_balance không hợp lệ: {method!r}")

    def collect_from_local_delta(self, delta_dir: str | Path | None = None) -> "metrics":
        """Đọc phân bố chunk theo shard_id từ bảng Delta local (data/processed/delta)."""
        from deltalake import DeltaTable
        from embedding_config import shard_id

        chunks_path = (Path(delta_dir) if delta_dir else ROOT / "data" / "processed" / "delta") / "chunks"
        if DeltaTable.is_deltatable(str(chunks_path)):
            table = DeltaTable(str(chunks_path))
            cols = {f.name for f in table.schema().fields}
            col_name = "shard_id" if "shard_id" in cols else "article_id"
            raw = table.to_pyarrow_dataset().to_table(columns=[col_name]).column(0).to_pylist()
            shards = raw if col_name == "shard_id" else [shard_id(aid) for aid in raw]
            counts = Counter(shards)
            self.node_loads = [float(counts[k]) for k in sorted(counts)]
            if len(counts) > 1:
                self.num_nodes = len(counts)
        return self

    def collect_from_spark_lakehouse(
        self,
        spark: Any,
        *,
        bronze_path: str | None = None,
        silver_state_path: str | None = None,
        gold_chunk_path: str | None = None,
        dlq_count: int = 0,
        use_event_time_for_replay: bool = False,
    ) -> "metrics":
        """Thu thập Throughput, Update Latency, Update Success Rate và Load Balance từ các bảng Delta trên Spark."""
        from delta.tables import DeltaTable
        from pyspark.sql import functions as F
        from common import config as stream_cfg

        b_path = bronze_path or stream_cfg.BRONZE_PATH
        s_path = silver_state_path or stream_cfg.SILVER_STATE_PATH
        g_path = gold_chunk_path or stream_cfg.GOLD_CHUNK_PATH
        if DeltaTable.isDeltaTable(spark, b_path) and DeltaTable.isDeltaTable(spark, s_path):
            bronze = spark.read.format("delta").load(b_path)
            state = spark.read.format("delta").load(s_path)
            pairs = bronze.groupBy("article_id", "revision_id").agg(
                F.min("event_time").alias("event_time"),
                F.min("ingest_time").alias("ingest_time"),
                F.first("source").alias("source"),
            )
            self.total_updates = pairs.count() + max(0, int(dlq_count))
            rows = pairs.join(state.select("article_id", "revision_id", "processed_at"), ["article_id", "revision_id"]).collect()
            self.succeeded_updates = len(rows)
            lats, starts, ends = [], [], []
            for r in rows:
                if r.processed_at is None:
                    continue
                end_ts = _to_epoch_seconds(r.processed_at)
                ref = r.event_time if (r.source != "replay" or use_event_time_for_replay) and r.event_time else r.ingest_time
                if ref is not None:
                    lats.append(max(0.0, end_ts - _to_epoch_seconds(ref)))
                if r.ingest_time is not None:
                    starts.append(_to_epoch_seconds(r.ingest_time))
                    ends.append(end_ts)
            if lats:
                self.update_latencies_s = lats
            if starts and max(ends) > min(starts):
                self.processed_articles = len(rows)
                self.processing_time_s = max(ends) - min(starts)
            parts = bronze.groupBy("kafka_partition").count().orderBy("kafka_partition").collect()
            if parts:
                self.node_loads = [float(r["count"]) for r in parts]
        if DeltaTable.isDeltaTable(spark, g_path):
            shards = spark.read.format("delta").load(g_path).groupBy("shard_id").count().orderBy("shard_id").collect()
            if len(shards) > 1:
                self.node_loads = [float(r["count"]) for r in shards]
        return self

    def collect_wikipedia_freshness(
        self,
        articles_delta_path: str | Path | None = None,
        *,
        sample_size: int = 20,
        contact: str = "DistributedRAG-course-metrics/1.0",
    ) -> "metrics":
        """Đối chiếu revision hiện có trong Delta với revision mới nhất trên Wikipedia API để đo Data Freshness (s)."""
        from deltalake import DeltaTable
        import requests

        path = Path(articles_delta_path) if articles_delta_path else ROOT / "data" / "processed" / "delta" / "articles"
        table = DeltaTable(str(path))
        cols = [c for c in ("article_id", "revision_id", "updated_at") if c in {f.name for f in table.schema().fields}]
        rows = table.to_pyarrow_dataset().to_table(columns=cols).to_pylist()[: max(1, int(sample_size))]
        if not rows:
            return self
        by_article = {int(r["article_id"]): r for r in rows}
        url, headers = "https://en.wikipedia.org/w/api.php", {"User-Agent": f"wiki-rag-metrics/1.0 ({contact})"}
        latest_map: dict[int, tuple[int, float]] = {}
        rev_ts_map: dict[int, float] = {}
        with requests.Session() as session:
            aids = list(by_article)
            for i in range(0, len(aids), 50):
                resp = session.get(url, params={
                    "action": "query", "prop": "revisions", "pageids": "|".join(map(str, aids[i:i + 50])),
                    "rvprop": "ids|timestamp", "formatversion": "2", "format": "json",
                }, headers=headers, timeout=20)
                resp.raise_for_status()
                for p in (resp.json().get("query") or {}).get("pages") or []:
                    if isinstance(p.get("pageid"), int) and p.get("revisions"):
                        r0 = p["revisions"][0]
                        latest_map[p["pageid"]] = (int(r0["revid"]), _to_epoch_seconds(r0["timestamp"]))
            need_revs = [
                int(by_article[a]["revision_id"]) for a, (l_rev, _) in latest_map.items()
                if int(by_article[a]["revision_id"]) < l_rev and not by_article[a].get("updated_at")
            ]
            for i in range(0, len(need_revs), 50):
                resp = session.get(url, params={
                    "action": "query", "prop": "revisions", "revids": "|".join(map(str, need_revs[i:i + 50])),
                    "rvprop": "ids|timestamp", "formatversion": "2", "format": "json",
                }, headers=headers, timeout=20)
                resp.raise_for_status()
                for p in (resp.json().get("query") or {}).get("pages") or []:
                    for rv in p.get("revisions") or []:
                        if isinstance(rv.get("revid"), int) and rv.get("timestamp"):
                            rev_ts_map[rv["revid"]] = _to_epoch_seconds(rv["timestamp"])
        lags = []
        for a, (l_rev, l_ts) in latest_map.items():
            loc_rev = int(by_article[a]["revision_id"])
            if loc_rev >= l_rev:
                lags.append(0.0)
            elif by_article[a].get("updated_at") or loc_rev in rev_ts_map:
                loc_ts = _to_epoch_seconds(by_article[a]["updated_at"]) if by_article[a].get("updated_at") else rev_ts_map[loc_rev]
                lags.append(max(0.0, l_ts - loc_ts))
        self.freshness_lags_s = lags
        return self

    def evaluate_online(
        self,
        questions: Sequence[str],
        *,
        retrieval: Any = None,
        reference_answers: Sequence[str] | None = None,
        relevant_ids: Sequence[Sequence[Any]] | None = None,
        id_field: str = "chunk_id",
        expand_queries: bool = True,
        generate_answers: bool = True,
    ) -> "metrics":
        """Đo Retrieval Latency (ms), End-to-End Latency (s) và Recall/Precision/Accuracy qua OnlineRetrieval."""
        if reference_answers is not None and len(reference_answers) != len(questions):
            raise ValueError("reference_answers phải cùng số phần tử với questions.")
        if relevant_ids is not None and len(relevant_ids) != len(questions):
            raise ValueError("relevant_ids phải cùng số phần tử với questions.")
        if retrieval is None:
            from online.retrieval import OnlineRetrieval

            retrieval = OnlineRetrieval()
        for question in questions:
            t_start = time.perf_counter()
            queries = retrieval.query_expansion(question) if expand_queries else [question]
            ranked = retrieval.reciprocal_rank_fusion(
                retrieval.lexical_search(queries) + retrieval.semantic_search(queries)
            )[: retrieval.top_k]
            self.retrieval_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
            self.retrieved_ids.append([doc.metadata.get(id_field) for doc, _ in ranked])
            if generate_answers:
                if ranked:
                    ctx = "\n\n".join(f"[{doc.metadata['chunk_id']}] {doc.page_content}" for doc, _ in ranked)
                    ans = retrieval.gemini_answering(retrieval.answer_template.format(question=question, context=ctx))
                else:
                    ans = "No matching Wikipedia excerpts were found."
                self.e2e_latencies_s.append(time.perf_counter() - t_start)
                self.predicted_answers.append(ans)
        if reference_answers is not None:
            self.reference_answers.extend(reference_answers)
        if relevant_ids is not None:
            self.relevant_ids.extend([list(ids) for ids in relevant_ids])
        return self

    def to_dict(self) -> dict[str, float]:
        return {
            "processing_throughput_articles_per_s": self.processing_throughput(),
            "update_latency_s": self.update_latency(),
            "data_freshness_s": self.data_freshness(),
            "speedup_x": self.speedup(),
            "parallel_efficiency_pct": self.parallel_efficiency(),
            "retrieval_latency_ms": self.retrieval_latency(),
            "recall": self.recall(),
            "precision": self.precision(),
            "accuracy": self.accuracy(),
            "end_to_end_latency_s": self.end_to_end_latency(),
            "update_success_rate": self.update_success_rate(),
            "load_balance": self.load_balance(),
        }

    def print_all_metric(self) -> dict[str, float]:
        s = self.to_dict()
        rows = [
            ("1. Processing Throughput", f"{s['processing_throughput_articles_per_s']:.4f} Articles/s"),
            ("2. Update Latency", f"{s['update_latency_s']:.4f} s"),
            ("3. Data Freshness", f"{s['data_freshness_s']:.4f} s"),
            ("4. Speedup", f"{s['speedup_x']:.4f} lần"),
            ("5. Parallel Efficiency", f"{s['parallel_efficiency_pct']:.2f} %"),
            ("6. Retrieval Latency", f"{s['retrieval_latency_ms']:.2f} ms"),
            ("7a. Recall", f"{s['recall']:.4f} ({s['recall'] * 100:.2f}%)"),
            ("7b. Precision", f"{s['precision']:.4f} ({s['precision'] * 100:.2f}%)"),
            ("7c. Accuracy", f"{s['accuracy']:.4f} ({s['accuracy'] * 100:.2f}%)"),
            ("8. End-to-End Latency", f"{s['end_to_end_latency_s']:.4f} s"),
            ("9. Update Success Rate", f"{s['update_success_rate']:.4f} ({s['update_success_rate'] * 100:.2f}%)"),
            ("10. Load Balance", f"{s['load_balance']:.4f} ({s['load_balance'] * 100:.2f}%)"),
        ]
        width = max(len(label) for label, _ in rows)
        sep = "=" * (width + 28)
        print(f"{sep}\nBẢNG ĐỘ ĐO HỆ THỐNG DISTRIBUTED RAG\n{sep}")
        for label, value in rows:
            print(f"{label:<{width}} : {value}")
        print(sep)
        return s


Metrics = metrics


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    metrics().collect_from_local_delta().print_all_metric()
