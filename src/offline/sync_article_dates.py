"""Cache enwiki creation dates for the local Wikipedia articles in Delta."""
from pathlib import Path

import pyarrow as pa
import requests
from deltalake import DeltaTable, write_deltalake


def sync(delta_dir: Path) -> None:
    target = delta_dir / "article_creation"
    known = set()
    if DeltaTable.is_deltatable(str(target)):
        known.update(DeltaTable(str(target)).to_pyarrow_table(columns=["article_id"]).column(0).to_pylist())
    ids = DeltaTable(str(delta_dir / "articles")).to_pyarrow_table(columns=["article_id"]).column(0)
    with requests.Session() as session:
        session.headers["User-Agent"] = "DistributedRAG-course-demo/1.0 (Wikipedia article history lookup)"
        for article_id in sorted(set(ids.to_pylist()) - known):
            response = session.get("https://en.wikipedia.org/w/api.php", params={
                "action": "query", "format": "json", "pageids": article_id, "prop": "revisions",
                "rvdir": "newer", "rvlimit": 1, "rvprop": "ids|timestamp",
            }, timeout=20)
            response.raise_for_status()
            page = response.json()["query"]["pages"].get(str(article_id), {})
            revisions = page.get("revisions", [])
            if not revisions or revisions[0].get("parentid") != 0:
                print(f"No verified first revision for {article_id}")
                continue
            revision = revisions[0]
            row = {"article_id": article_id, "created_at": revision["timestamp"],
                   "first_revision_id": revision["revid"]}
            write_deltalake(str(target), pa.Table.from_pylist([row]), mode="append")
            print(article_id, row["created_at"])


if __name__ == "__main__":
    sync(Path(__file__).resolve().parents[2] / "data/processed/delta")
