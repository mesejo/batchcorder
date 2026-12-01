# batchcorder-core

Replayable cache for read-once Arrow record-batch streams.

`StreamCache` wraps an `Upstream` that can only be read once and lets any
number of independent `StreamCacheReader`s replay it. Batches are pulled
lazily and kept in memory or spilled to an Arrow IPC file on disk. Under a
bounded policy (`Bounding::Counted` or `Bounding::Sealed`) a batch is evicted
once every reader that needs it has passed it; the default,
`Bounding::Unbounded`, never evicts.

This is the pure-Rust core of the [batchcorder](https://github.com/mesejo/batchcorder)
Python library; it has no Python dependency.
