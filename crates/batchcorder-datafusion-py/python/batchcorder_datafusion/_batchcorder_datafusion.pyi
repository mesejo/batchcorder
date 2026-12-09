import os
import typing

import pyarrow as pa
from typing_extensions import CapsuleType

__all__ = ["TeeTableProvider"]

class _ArrowStreamExportable(typing.Protocol):
    def __arrow_c_stream__(
        self, requested_schema: CapsuleType | None = None
    ) -> object: ...

@typing.final
class TeeTableProvider:
    def __new__(
        cls,
        reader: _ArrowStreamExportable,
        *,
        memory_capacity: int | None = None,
        disk_path: str | os.PathLike[str] | None = None,
        disk_capacity: int | None = None,
        write_policy: typing.Literal["on_insertion", "on_eviction"] = "on_insertion",
        bounding: typing.Literal["sealed", "unbounded"] = "sealed",
    ) -> TeeTableProvider: ...
    def __datafusion_table_provider__(self, session: object) -> CapsuleType: ...
    @property
    def schema(self) -> pa.Schema: ...
    @property
    def scans_planned(self) -> int: ...
    @property
    def scans_executed(self) -> int: ...
    @property
    def ingested_count(self) -> int: ...
    @property
    def evicted_count(self) -> int: ...
    @property
    def upstream_exhausted(self) -> bool: ...
    @property
    def is_sealed(self) -> bool: ...
    def seal(self) -> None: ...
    def close(self) -> None: ...
