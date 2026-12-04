"""Unit test cho create_table_if_missing: hai job cùng tạo một bảng Delta thì job tạo sau không bị dừng."""
import pytest
from delta.exceptions import (
    ConcurrentWriteException, DeltaConcurrentModificationException, MetadataChangedException, ProtocolChangedException,
)

from common.spark import create_table_if_missing

PATH = "s3a://lakehouse/bronze/articles"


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


def test_creates_the_table_once():
    builder = FakeBuilder(None)
    create_table_if_missing(None, builder, PATH)
    assert builder.executed == 1


@pytest.mark.parametrize("error_type", [
    ProtocolChangedException, MetadataChangedException, ConcurrentWriteException, DeltaConcurrentModificationException,
])
def test_runs_create_again_after_another_job_created_the_table(error_type):
    builder = FakeBuilder(error_type(message="concurrent update"), None)
    create_table_if_missing(None, builder, PATH)
    assert builder.executed == 2


def test_second_conflict_is_raised():
    builder = FakeBuilder(ProtocolChangedException(message="first"), MetadataChangedException(message="second"))
    with pytest.raises(MetadataChangedException):
        create_table_if_missing(None, builder, PATH)
    assert builder.executed == 2


def test_other_errors_are_raised_without_retry():
    builder = FakeBuilder(ValueError("schema mismatch"))
    with pytest.raises(ValueError):
        create_table_if_missing(None, builder, PATH)
    assert builder.executed == 1
