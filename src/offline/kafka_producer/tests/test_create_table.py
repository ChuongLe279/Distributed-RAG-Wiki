"""Unit test cho create_table_if_missing: hai job cùng tạo một bảng Delta thì job tạo sau không bị dừng."""
import pytest
from delta.exceptions import (
    ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException, ProtocolChangedException,
)
from pyspark.errors import AnalysisException

from common import spark as spark_module
from common.spark import create_table_if_missing

PATH = "s3a://lakehouse/bronze/articles"
NON_EMPTY_LOCATION = "DELTA_CREATE_TABLE_WITH_NON_EMPTY_LOCATION"


def being_created(condition: str = NON_EMPTY_LOCATION) -> AnalysisException:
    """Lỗi Delta khi job kia đã tạo _delta_log nhưng chưa ghi xong commit đầu tiên."""
    return AnalysisException(message=f"[{condition}] table is being created", errorClass=condition)


class FakeBuilder:
    """Thay cho DeltaTable.createIfNotExists(...): lần gọi execute() thứ i báo ``errors[i]`` (None là thành công)."""

    def __init__(self, *errors: Exception | None):
        self.errors = list(errors)
        self.executed = 0

    def execute(self):
        error = self.errors[self.executed] if self.executed < len(self.errors) else None
        self.executed += 1
        if error is not None:
            raise error


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Ghi lại thời gian chờ giữa các lần thử thay vì ngủ thật."""
    recorded = []
    monkeypatch.setattr(spark_module.time, "sleep", recorded.append)
    return recorded


def test_creates_the_table_once(waits):
    builder = FakeBuilder(None)
    create_table_if_missing(None, builder, PATH)
    assert builder.executed == 1
    assert waits == []


@pytest.mark.parametrize("make_error", [
    lambda: ProtocolChangedException(message="concurrent update"),
    lambda: MetadataChangedException(message="concurrent update"),
    lambda: ConcurrentWriteException(message="concurrent update"),
    lambda: DeltaConcurrentModificationException(message="concurrent update"),
    lambda: being_created(NON_EMPTY_LOCATION),
    lambda: being_created("DELTA_TABLE_NOT_FOUND"),
], ids=["protocol", "metadata", "write", "modification", "location-not-empty", "log-without-commit"])
def test_runs_create_again_while_another_job_creates_the_table(make_error, waits):
    builder = FakeBuilder(make_error(), None)
    create_table_if_missing(None, builder, PATH)
    assert builder.executed == 2
    assert waits == [1.0]


def test_waits_longer_each_time_until_the_other_job_is_done(waits):
    builder = FakeBuilder(being_created(), being_created(), ProtocolChangedException(message="x"), None)
    create_table_if_missing(None, builder, PATH)
    assert builder.executed == 4
    assert waits == [1.0, 2.0, 3.0]


def test_gives_up_after_the_last_attempt(waits):
    builder = FakeBuilder(*(being_created() for _ in range(3)))
    with pytest.raises(AnalysisException):
        create_table_if_missing(None, builder, PATH, attempts=3)
    assert builder.executed == 3
    assert waits == [1.0, 2.0]


@pytest.mark.parametrize("error", [
    ValueError("schema mismatch"),
    AnalysisException(message="[DELTA_CREATE_TABLE_SCHEME_MISMATCH] x", errorClass="DELTA_CREATE_TABLE_SCHEME_MISMATCH"),
], ids=["value-error", "other-analysis-error"])
def test_other_errors_are_raised_without_retry(error, waits):
    builder = FakeBuilder(error)
    with pytest.raises(type(error)):
        create_table_if_missing(None, builder, PATH)
    assert builder.executed == 1
    assert waits == []
