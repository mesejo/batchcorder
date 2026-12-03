# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Type-level tests for the public API, checked by pyright as well as pytest.

Each ``# pyright: ignore[...]`` below marks a call pyright must reject.  The
file-level ``reportUnnecessaryTypeIgnoreComment`` turns an ignore that no
longer suppresses anything into an error, so the pyright hook fails if a
rejection stops happening.
"""

import pyarrow as pa
import pytest
from typing_extensions import CapsuleType, assert_type

from batchcorder import (
    ArrowSchemaExportable,
    ArrowStreamExportable,
    CastingStreamCache,
    StreamCache,
)


TABLE = pa.table({"x": [1, 2, 3]})


def test_record_batch_reader_is_stream_exportable():
    reader = pa.RecordBatchReader.from_batches(TABLE.schema, TABLE.to_batches())
    assert isinstance(reader, ArrowStreamExportable)
    assert isinstance(TABLE.schema, ArrowSchemaExportable)
    assert StreamCache(reader).reader().cast(TABLE.schema).read_all() == TABLE


def test_capsule_methods_return_capsules():
    cache = StreamCache(TABLE)
    casting = cache.cast(TABLE.schema)
    assert_type(casting, CastingStreamCache)
    capsules = [
        assert_type(cache.__arrow_c_stream__(), CapsuleType),
        assert_type(cache.__arrow_c_schema__(), CapsuleType),
        assert_type(casting.__arrow_c_stream__(), CapsuleType),
        assert_type(casting.__arrow_c_schema__(), CapsuleType),
        assert_type(cache.reader().__arrow_c_schema__(), CapsuleType),
        assert_type(cache.reader().__arrow_c_stream__(), CapsuleType),
    ]
    assert all(isinstance(c, CapsuleType) for c in capsules)


def test_non_arrow_reader_is_rejected():
    with pytest.raises(TypeError, match="RecordBatchReader"):
        StreamCache(object())  # pyright: ignore[reportArgumentType]


def test_unknown_write_policy_is_rejected():
    with pytest.raises(ValueError, match="write_policy"):
        StreamCache(TABLE, write_policy="bogus")  # pyright: ignore[reportArgumentType]


class _ObjectCapsuleExporter:
    """An exporter typed like datafusion's DataFrame: the capsule is ``object``."""

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        return TABLE.__arrow_c_stream__(requested_schema)

    def __arrow_c_schema__(self) -> object:
        return TABLE.schema.__arrow_c_schema__()


def test_object_typed_exporter_is_accepted():
    exporter = _ObjectCapsuleExporter()
    cache = StreamCache(exporter)
    assert pa.table(cache.cast(exporter)) == TABLE


class _CapsuleTypedExporter:
    """An exporter that narrows ``requested_schema`` to a capsule."""

    def __arrow_c_stream__(
        self, requested_schema: CapsuleType | None = None
    ) -> CapsuleType:
        return TABLE.__arrow_c_stream__(requested_schema)


def test_capsule_typed_exporter_is_accepted():
    assert pa.table(StreamCache(_CapsuleTypedExporter())) == TABLE
