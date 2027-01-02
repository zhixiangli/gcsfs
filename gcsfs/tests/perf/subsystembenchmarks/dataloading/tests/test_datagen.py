import gc
import io
import json
import sys

import pytest

from gcsfs.tests.perf._common.test_imports import import_optional

pa = import_optional("pyarrow")
pq = import_optional("pyarrow.parquet")
import_optional("numpy")

import fsspec  # noqa: E402

from gcsfs.tests.perf.subsystembenchmarks.dataloading import datagen  # noqa: E402


def _prefix(tmp_path):
    """On-disk prefix: shards are written by worker processes, which share no in-memory fs."""
    return f"{tmp_path}/data/"


def test_pretok_parquet_shapes_and_rowgroups(tmp_path):
    prefix = _prefix(tmp_path)
    man = datagen.ingest_dataset(
        prefix,
        fmt="pretok_parquet",
        seq_len=16,
        file_count=3,
        rows_per_file=100,
        row_group_size=25,
    )
    assert man["fmt"] == "pretok_parquet"
    assert man["file_count"] == 3
    assert man["sample_count"] == 300
    assert man["corpus_bytes"] > 0
    fs, root = fsspec.core.url_to_fs(prefix)
    files = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))
    assert len(files) == 3
    with fs.open(files[0], "rb") as f:
        pf = pq.ParquetFile(f)
    assert pf.num_row_groups == 4
    assert [pf.metadata.row_group(i).num_rows for i in range(4)] == [25, 25, 25, 25]
    assert set(pf.schema_arrow.names) == {"tokens", "label"}


def test_text_parquet_has_text_column(tmp_path):
    prefix = _prefix(tmp_path)
    datagen.ingest_dataset(
        prefix,
        fmt="text_parquet",
        seq_len=16,
        file_count=2,
        rows_per_file=10,
        row_group_size=10,
    )
    fs, root = fsspec.core.url_to_fs(prefix)
    f0 = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))[0]
    with fs.open(f0, "rb") as fh:
        pf = pq.ParquetFile(fh)
    assert set(pf.schema.names) == {"text", "label"}
    assert "string" in str(pf.schema_arrow.field("text").type)


def test_pretok_jsonl_lines_parse(tmp_path):
    prefix = _prefix(tmp_path)
    man = datagen.ingest_dataset(
        prefix,
        fmt="pretok_jsonl",
        seq_len=8,
        file_count=2,
        rows_per_file=5,
        row_group_size=0,
    )
    assert man["sample_count"] == 10
    fs, root = fsspec.core.url_to_fs(prefix)
    f0 = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".jsonl"))[0]
    lines = fs.cat(f0).decode().strip().splitlines()
    assert len(lines) == 5
    obj = json.loads(lines[0])
    assert set(obj) == {"tokens", "label"} and len(obj["tokens"]) == 8


def test_unknown_format_raises(tmp_path):
    with pytest.raises(ValueError):
        datagen.ingest_dataset(
            _prefix(tmp_path),
            fmt="bogus",
            seq_len=4,
            file_count=1,
            rows_per_file=1,
            row_group_size=1,
        )


class _RecordingFile:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _RecordingFS:
    def __init__(self, handle=None):
        self.file = _RecordingFile() if handle is None else handle
        self.open_calls = []

    def open(self, path, mode, **kwargs):
        self.open_calls.append((path, mode, kwargs))
        return self.file


def test_row_groups_are_streamed_not_buffered_whole(monkeypatch):
    """Shards reach gigabytes and are written concurrently; a chunked writer caps RAM at one
    row group rather than buffering the full shard."""
    written_chunk_rows = []
    closed = []

    class _RecordingParquetWriter:
        def __init__(self, where, schema, compression=None):
            self.is_open = True
            self.where = where
            self.schema = schema
            self.compression = compression

        def write_table(self, table):
            written_chunk_rows.append(table.num_rows)

        def close(self):
            self.is_open = False
            closed.append(True)

    monkeypatch.setattr(pq, "ParquetWriter", _RecordingParquetWriter)
    fs = _RecordingFS()

    path = datagen._write_pretok_parquet(
        fs, "root", 0, seq_len=8, rows=100, row_group_size=25
    )

    assert path == "root/shard_00000.parquet"
    assert fs.open_calls == [
        ("root/shard_00000.parquet", "wb", {"finalize_on_close": True})
    ]
    assert written_chunk_rows == [25, 25, 25, 25]
    assert closed == [True]


def test_parquet_write_error_propagates_unmasked_on_aborted_handle(monkeypatch):
    """Errors during Parquet shard writes must not be masked by ParquetWriter.close()."""

    seen = []
    monkeypatch.setattr(sys, "unraisablehook", seen.append)
    fs = _RecordingFS(handle=io.BytesIO())
    schema = pa.schema([("x", pa.int64())])
    calls = 0

    def failing_chunk(n):
        nonlocal calls
        calls += 1
        if calls == 2:
            # Simulate an aborted ZonalFile that is already closed when chunk 2 fails.
            fs.file.close()
            raise OSError("501 appendable write failed")
        return pa.table({"x": list(range(n))}, schema=schema)

    with pytest.raises(OSError, match="501 appendable write failed"):
        datagen._write_parquet_shard(fs, "root", 0, 10, 5, schema, failing_chunk)

    assert fs.open_calls == [
        ("root/shard_00000.parquet", "wb", {"finalize_on_close": True})
    ]
    gc.collect()
    assert seen == []


def test_parquet_close_error_propagates_without_unraisable_on_gc(monkeypatch):
    """A failing ParquetWriter.close() must propagate unmasked and not retry in __del__."""
    seen = []
    monkeypatch.setattr(sys, "unraisablehook", seen.append)

    class _FailFooterBytesIO(io.BytesIO):
        fail = False

        def write(self, data):
            if self.fail:
                raise OSError("footer write failed")
            return super().write(data)

    buf = _FailFooterBytesIO()
    close_calls = 0
    del_calls = 0

    class _FailCloseWriter(pq.ParquetWriter):
        def close(self):
            nonlocal close_calls
            close_calls += 1
            buf.fail = True
            return super().close()

        def __del__(self):
            nonlocal del_calls
            del_calls += 1
            return super().__del__()

    monkeypatch.setattr(pq, "ParquetWriter", _FailCloseWriter)
    fs = _RecordingFS(handle=buf)
    schema = pa.schema([("x", pa.int64())])

    with pytest.raises(OSError, match="footer write failed"):
        datagen._write_parquet_shard(
            fs,
            "root",
            0,
            5,
            5,
            schema,
            lambda n: pa.table({"x": list(range(n))}, schema=schema),
        )

    gc.collect()
    assert close_calls == 1
    assert del_calls == 1
    assert seen == []


def test_jsonl_shard_is_streamed_not_buffered_whole():
    """Verify that pretok_jsonl writes chunk-sized batches in order without buffering entire shard."""
    fs = _RecordingFS()
    path = datagen._write_pretok_jsonl(
        fs, "root", 0, seq_len=4, rows=10, row_group_size=3
    )
    assert path == "root/shard_00000.jsonl"
    assert fs.open_calls == [
        ("root/shard_00000.jsonl", "wb", {"finalize_on_close": True})
    ]
    assert len(fs.file.writes) == 4
    lines = b"".join(fs.file.writes).decode().strip().splitlines()
    assert len(lines) == 10
    assert all(len(json.loads(line)["tokens"]) == 4 for line in lines)


def test_ingest_workers_scales_and_caps(monkeypatch):
    """Verify ingest worker count calculation and cap behavior."""
    monkeypatch.delenv("GCSFS_SUBSYSTEM_INGEST_THREADS", raising=False)
    assert datagen.ingest_workers(4) == 4
    assert datagen.ingest_workers(10_000) == datagen._MAX_INGEST_THREADS
    assert datagen._MAX_INGEST_THREADS >= 64
    monkeypatch.setenv("GCSFS_SUBSYSTEM_INGEST_THREADS", "128")
    assert datagen.ingest_workers(10_000) == 128
    assert datagen.ingest_workers(0) == 1


def test_shards_are_written_across_worker_processes(tmp_path):
    """Shard synthesis is CPU-bound under the GIL, so the pool must be processes, not threads."""
    man = datagen.ingest_dataset(
        _prefix(tmp_path),
        fmt="pretok_parquet",
        seq_len=4,
        file_count=8,
        rows_per_file=2,
        row_group_size=2,
    )
    assert man["writer_process_count"] > 1


def test_corpus_bytes_are_deterministic_across_runs(tmp_path):
    """Shard content is seeded by index alone, so a rerun reproduces the corpus byte for byte."""
    kwargs = dict(
        fmt="text_parquet", seq_len=8, file_count=3, rows_per_file=10, row_group_size=5
    )
    first = datagen.ingest_dataset(_prefix(tmp_path / "a"), **kwargs)
    second = datagen.ingest_dataset(_prefix(tmp_path / "b"), **kwargs)
    assert first["corpus_bytes"] == second["corpus_bytes"]
    fs, _ = fsspec.core.url_to_fs(str(tmp_path))
    assert fs.cat(f"{tmp_path}/a/data/shard_00000.parquet") == fs.cat(
        f"{tmp_path}/b/data/shard_00000.parquet"
    )


def test_pretok_parquet_feature_columns(tmp_path):
    prefix = _prefix(tmp_path)
    man = datagen.ingest_dataset(
        prefix,
        fmt="pretok_parquet",
        seq_len=4,
        file_count=2,
        rows_per_file=100,
        row_group_size=50,
        fmt_options=dict(feature_column_count=40, feature_value_bytes=8),
    )
    assert man["sample_count"] == 200
    fs, root = fsspec.core.url_to_fs(prefix)
    f0 = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))[0]
    with fs.open(f0, "rb") as fh:
        md = pq.ParquetFile(fh).metadata
    assert md.num_row_groups == 2
    # Leaf paths: the tokens list column's leaf is "tokens.list.element".
    names = [md.schema.column(i).path.split(".")[0] for i in range(md.num_columns)]
    assert names[:2] == ["tokens", "label"]
    assert names[2:] == datagen.feature_column_names(40)
    for i, width in enumerate(datagen.feature_column_widths(40, 8)):
        # Plain binary pages: 4-byte length + value per row, plus page headers.
        assert md.row_group(0).column(i + 2).total_uncompressed_size >= 50 * (4 + width)


def test_feature_column_widths_vary_around_the_mean():
    widths = datagen.feature_column_widths(1000, 12)
    assert min(widths) >= 1
    assert abs(sum(widths) / 1000 - 12) < 0.5
    assert len(set(widths)) > 10


def test_feature_projection_run_length_clusters_columns():
    def runs(indices):
        return 1 + sum(1 for a, b in zip(indices, indices[1:]) if b != a + 1)

    scattered = datagen.feature_projection(1134, 286, run_length=1)
    clustered = datagen.feature_projection(1134, 286, run_length=16)
    for cols in (scattered, clustered):
        assert len(cols) == len(set(cols)) == 286
        assert cols == sorted(cols)
    assert runs(scattered) > 150
    assert runs(clustered) <= 286 // 16 + 1
    assert scattered == datagen.feature_projection(1134, 286, run_length=1)
    # The schema's partial last block can be picked, and never overflows the sample.
    assert len(datagen.feature_projection(10, 9, run_length=4)) == 9
    assert max(clustered) >= 1120  # 1134 % 16 leaves a 14-column tail block
    # 0 or >= count selects every feature column.
    assert datagen.feature_projection(20, 0) == list(range(20))
    assert datagen.feature_projection(20, 25) == list(range(20))


def test_open_shard_writer_discards_http_gcsfile_without_finalizing_on_error():
    from gcsfs.core import GCSFile
    from gcsfs.zonal_file import ZonalFile

    events = []

    class _FakeHTTPGCSFile(GCSFile):
        def __init__(self, location, *, fail_discard=False):
            self.location = location
            self.closed = False
            self.mode = "wb"
            self._fail_discard = fail_discard

        def discard(self):
            events.append(("discard", self.location))
            if self._fail_discard:
                raise RuntimeError("discard failed")
            if self.location is not None:
                self.location = None
                self.closed = True

        def close(self):
            if not self.closed:
                events.append(("finalize_close",))
                self.closed = True

    class _FakeZonalFile(ZonalFile):
        def __init__(self):
            self.closed = False
            self.mode = "wb"

        def discard(self):
            events.append(("zonal_discard",))

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            events.append(("zonal_exit", exc_info[0]))
            self.closed = True
            return False

    for loc, fail_discard in (
        ("https://upload.example/session-1", False),
        (None, False),
        ("https://upload.example/session-2", True),
    ):
        events.clear()
        handle = _FakeHTTPGCSFile(loc, fail_discard=fail_discard)
        fs = _RecordingFS(handle=handle)
        with pytest.raises(RuntimeError, match="boom"):
            with datagen.open_shard_writer(fs, "b/shard.parquet"):
                raise RuntimeError("boom")
        assert fs.open_calls == [("b/shard.parquet", "wb", {"finalize_on_close": True})]
        assert handle.closed is True
        assert events == [("discard", loc)], events

    # Normal exit calls close() without discarding.
    events.clear()
    ok_handle = _FakeHTTPGCSFile("https://upload.example/session-ok")
    ok_fs = _RecordingFS(handle=ok_handle)
    with datagen.open_shard_writer(ok_fs, "b/shard.parquet"):
        pass
    assert ok_fs.open_calls == [("b/shard.parquet", "wb", {"finalize_on_close": True})]
    assert ok_handle.closed is True
    assert events == [("finalize_close",)], events

    # ZonalFile relies on its own __exit__ instead of HTTP discard().
    events.clear()
    zonal = _FakeZonalFile()
    zonal_fs = _RecordingFS(handle=zonal)
    with pytest.raises(RuntimeError, match="zonal boom"):
        with datagen.open_shard_writer(zonal_fs, "b/shard.parquet"):
            raise RuntimeError("zonal boom")
    assert zonal_fs.open_calls == [
        ("b/shard.parquet", "wb", {"finalize_on_close": True})
    ]
    assert zonal.closed is True
    assert events == [("zonal_exit", RuntimeError)], events
