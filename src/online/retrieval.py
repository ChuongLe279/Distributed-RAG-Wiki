"""Hybrid retrieval over the Wikipedia Delta chunks and their Milvus index."""
import os
import re
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Lock

from deltalake import DeltaTable
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from pymilvus import MilvusClient
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[2]
# Allow direct execution: the model and collection come from src/embedding_config.py, shared with batch and streaming.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from embedding_config import EMBEDDING_MODEL, MILVUS_COLLECTION, MILVUS_METRIC, chunk_content  # noqa: E402

CHUNK_FIELDS = ["article_id", "revision_id", "chunk_index", "content"]
# Gold names the chunk columns chunk_idx and passage; renaming keeps chunk_id equal to the Milvus id.
GOLD_FIELDS = {"article_id": "article_id", "revision_id": "revision_id", "chunk_idx": "chunk_index", "passage": "content"}


def storage_options() -> dict[str, str]:
    """deltalake options for the MinIO bucket that holds the Gold tables."""
    return {
        "AWS_ENDPOINT_URL": os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
        "AWS_ACCESS_KEY_ID": os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        "AWS_SECRET_ACCESS_KEY": os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        "AWS_REGION": "us-east-1",
        "AWS_ALLOW_HTTP": "true",
    }


def chunk_document(row: dict) -> Document:
    metadata = {key: row[key] for key in CHUNK_FIELDS if key != "content"}
    metadata["chunk_id"] = "{article_id}:{revision_id}:{chunk_index}".format(**metadata)
    return Document(page_content=row["content"], metadata=metadata)


@dataclass
class OnlineRetrieval:
    fusion_template: str = (
        "Generate three alternative search questions for retrieving Wikipedia excerpts. "
        "Use the language of the original question. Return only the questions, "
        "one per line, without numbering or bullets. "
        "Original question: {question}"
    )
    answer_template: str = (
        "Answer the question in one or two simple paragraph, using only the information below. "
        "It is important to say you don't know if the information is not enough.\n\n"
        "Question: {question}\n\nContext:\n{context}"
    )
    client: MilvusClient | None = None
    embeddings: HuggingFaceEmbeddings | None = None
    parquet: str = str(ROOT / "data" / "processed" / "delta" / "chunks")
    top_k: int = 5
    _gold_index_cache: tuple | None = field(default=None, init=False, repr=False)
    _gold_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self):
        load_dotenv(ROOT / ".env")
        # GOLD_CHUNK_URI=s3://lakehouse/gold/chunks makes lexical search read Gold on MinIO.
        self.parquet = os.getenv("GOLD_CHUNK_URI", self.parquet)
        if self.top_k < 1:
            raise ValueError("top_k must be positive")

    def query_expansion(self, question: str) -> list[str]:
        prompt = self.fusion_template.format(question=question)
        queries = [question]
        seen = {question.casefold()}
        for _ in range(2):
            for line in self.gemini_answering(prompt).splitlines():
                query = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line.strip()).strip()
                if query and query.casefold() not in seen:
                    queries.append(query)
                    seen.add(query.casefold())
                    if len(queries) == 4:
                        return queries
            prompt += "\nAvoid repeating these questions:\n" + "\n".join(queries)
        raise RuntimeError("Gemini returned fewer than three distinct alternative questions.")

    def _gold_rows(self, table: DeltaTable) -> list[dict]:
        rows = []
        for row in table.to_pyarrow_table(columns=[*GOLD_FIELDS, "title"]).to_pylist():
            renamed = {name: row[column] for column, name in GOLD_FIELDS.items()}
            # Milvus stores the title before the passage; Gold keeps them in separate columns.
            renamed["content"] = chunk_content(row["title"], renamed["content"] or "")
            rows.append(renamed)
        return rows

    def _gold_index(self) -> tuple[list[Document], TfidfVectorizer, object]:
        """TF-IDF over the Gold chunks, rebuilt only after the table gets a new Delta version."""
        table = DeltaTable(self.parquet, storage_options=storage_options())
        with self._gold_lock:
            if self._gold_index_cache is None or self._gold_index_cache[0] != table.version():
                self._gold_index_cache = (table.version(), *self._tfidf_index(self._gold_rows(table)))
            return self._gold_index_cache[1:]

    def _tfidf_index(self, rows: list[dict]) -> tuple[list[Document], TfidfVectorizer, object]:
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        tokenize = vectorizer.build_tokenizer()
        documents = [chunk_document(row) for row in rows if tokenize(row["content"] or "")]
        matrix = vectorizer.fit_transform(doc.page_content for doc in documents) if documents else None
        return documents, vectorizer, matrix

    def lexical_search(self, expanded_queries: list[str]) -> list[list[Document]]:
        if not expanded_queries:
            return []
        if self.parquet.startswith("s3://"):
            documents, vectorizer, matrix = self._gold_index()
        else:
            rows = DeltaTable(self.parquet).to_pyarrow_table(columns=CHUNK_FIELDS).to_pylist()
            documents, vectorizer, matrix = self._tfidf_index(rows)
        if not documents:
            return [[] for _ in expanded_queries]

        scores = (vectorizer.transform(expanded_queries) @ matrix.T).tocsr() # type: ignore
        rankings = []
        for row in scores:
            hits = sorted(zip(row.indices, row.data), key=lambda hit: (-hit[1], hit[0]))
            rankings.append([documents[index] for index, _ in hits[:self.top_k]])
        return rankings

    @cached_property
    def vector_store(self) -> MilvusClient:
        return self.client or MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"))

    def semantic_search(self, expanded_queries: list[str]) -> list[list[Document]]:
        if not expanded_queries:
            return []
        if self.embeddings is None:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
            )
        results = self.vector_store.search(
            collection_name=MILVUS_COLLECTION,
            data=[self.embeddings.embed_query(query) for query in expanded_queries],
            anns_field="embedding",
            search_params={"metric_type": MILVUS_METRIC, "params": {}},
            output_fields=CHUNK_FIELDS,
            limit=self.top_k,
        )
        return [[chunk_document(hit["entity"]) for hit in hits] for hits in results]

    def reciprocal_rank_fusion(self, results: list[list[Document]], k: int = 60):
        if k < 1:
            raise ValueError("k must be positive")
        scores = {}
        documents = {}
        for ranking in results:
            seen = set()
            for rank, document in enumerate(ranking):
                key = document.metadata["chunk_id"]
                if key not in seen:
                    scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
                    documents[key] = document
                    seen.add(key)
        return [(documents[key], scores[key]) for key in sorted(scores, key=scores.get, reverse=True)] # type: ignore

    def format_qa_pair(self, questions: list[str], answers: list[str]) -> str:
        return "\n\n".join(
            f"Question {i}: {question}\nAnswer {i}: {answer}"
            for i, (question, answer) in enumerate(zip(questions, answers), start=1)
        )

    def answer_with_sources(self, question: str, *, verbose: bool = False) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("question must contain text")
        if verbose:
            print(f"Câu hỏi gốc\n{question}", flush=True)
        queries = self.query_expansion(question)
        if verbose:
            print(f"\n{len(queries) - 1} câu hỏi mở rộng")
            for number, query in enumerate(queries[1:], start=1):
                print(f"{number}. {query}", flush=True)
        lexical = self.lexical_search(queries)
        semantic = self.semantic_search(queries)
        candidates = {}
        for method, rankings in (("Delta · TF-IDF", lexical), ("Milvus · BGE", semantic)):
            for hits in rankings:
                for doc in hits:
                    chunk_id = doc.metadata["chunk_id"]
                    candidate = candidates.setdefault(chunk_id, {
                        **doc.metadata, "methods": [], "excerpt": doc.page_content,
                    })
                    if method not in candidate["methods"]:
                        candidate["methods"].append(method)
        result = {"expanded_queries": queries[1:], "candidates": list(candidates.values()), "sources": []}
        ranked = self.reciprocal_rank_fusion(lexical + semantic)[:self.top_k]
        if not ranked:
            return {**result, "answer": "No matching Wikipedia excerpts were found."}
        dates_path = str(Path(self.parquet).with_name("article_creation"))
        dates = {}
        # Gold has no article_creation table, and Path() cannot hold an s3:// URI.
        if not self.parquet.startswith("s3://") and DeltaTable.is_deltatable(dates_path):
            ids = list({doc.metadata["article_id"] for doc, _ in ranked})
            rows = DeltaTable(dates_path).to_pyarrow_table(filters=[("article_id", "in", ids)])
            dates = {row["article_id"]: row for row in rows.to_pylist()}
        sources = []
        for doc, _ in ranked:
            meta = doc.metadata
            first = dates.get(meta["article_id"], {})
            sources.append({**meta, "created_at": first.get("created_at"),
                            "first_revision_id": first.get("first_revision_id"),
                            "methods": candidates[meta["chunk_id"]]["methods"],
                            "excerpt": doc.page_content})
        context = "\n\n".join(
            f"[{doc.metadata['chunk_id']}] {doc.page_content}" for doc, _ in ranked
        )
        if verbose:
            for source in sources:
                print(f"Article {source['article_id']} | Created: {source['created_at'] or 'unknown'}", flush=True)
            print(f"\nCác đoạn văn liên quan\n{context}", flush=True)
        answer = self.gemini_answering(self.answer_template.format(question=question, context=context))
        return {**result, "answer": answer, "sources": sources}

    def retrieve_and_rag(self, question: str, *, verbose: bool = False) -> str:
        return self.answer_with_sources(question, verbose=verbose)["answer"]

    def gemini_answering(self, doc: str) -> str:
        from google import genai

        key = os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API")
        if not key:
            raise ValueError("Set GEMINI_API_KEY or GEMINI_API in the project .env file.")
        with genai.Client(api_key=key) as client:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL") or "gemini-2.5-flash", contents=doc
            )
            if not response.text:
                raise RuntimeError("Gemini returned no answer text.")
            return response.text

    def run(self, question: str) -> str:
        return self.retrieve_and_rag(question)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8") # type: ignore
    question = "Apache Kafka là gì và được dùng để xử lý dữ liệu thời gian thực như thế nào?"
    answer = OnlineRetrieval().retrieve_and_rag(question, verbose=True)
    print(f"\nCâu trả lời cuối cùng\n{answer}")
