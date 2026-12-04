"""Unit test cho các hàm của nhánh batch (src/offline/tasks.py) mà nhánh streaming dựa vào. Không cần Spark."""
import types

from offline import tasks


class FakeWriter:
    """Giả lập DataFrame.write: ghi lại đường dẫn được save."""

    def __init__(self):
        self.saved = []

    def format(self, name):
        assert name == "delta"
        return self

    def mode(self, mode):
        assert mode == "overwrite"
        return self

    def save(self, path):
        self.saved.append(path)


def test_delta_table_keeps_s3a_uri_and_only_creates_local_folders(tmp_path, monkeypatch):
    """CommonPipeline ghi được lên MinIO (s3a://) để aggregator đọc, mà không tạo thư mục rác "s3a:" ở máy chạy."""
    monkeypatch.chdir(tmp_path)
    writer = FakeWriter()
    frame = types.SimpleNamespace(write=writer)
    local = tmp_path / "delta" / "chunks"
    tasks.create_delta_lake_table(frame, "s3a://lakehouse/batch/articles")
    tasks.create_delta_lake_table(frame, str(local))
    assert writer.saved == ["s3a://lakehouse/batch/articles", str(local)]
    assert [path.name for path in tmp_path.iterdir()] == ["delta"]
    assert local.is_dir()
