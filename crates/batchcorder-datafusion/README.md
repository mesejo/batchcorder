# batchcorder-datafusion

DataFusion `TableProvider` that tees one read-once Arrow stream to every scan
of a table in a query, built on
[batchcorder-core](https://crates.io/crates/batchcorder-core).

The major version of this crate is the DataFusion major it is built on.
