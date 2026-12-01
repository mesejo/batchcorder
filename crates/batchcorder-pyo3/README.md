# batchcorder-pyo3

PyO3 glue for building Python extensions on
[batchcorder-core](https://crates.io/crates/batchcorder-core): `build_cache`
builds a `StreamCache` over an Arrow C stream imported from Python, with the
GIL handling that a Python-backed upstream needs, plus argument parsing and
error mapping shared by the `batchcorder` and `batchcorder-datafusion`
extensions.
