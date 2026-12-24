# Changelog

All notable changes to `subbit-databricks` are documented in this file.

## [0.2.0] - 2026-12-25

### Added
- **DeltaVRAM Medallion Stage (`deltavram_stream_runs`):** Added Bronze -> Silver (`quarantine_rate_pct` and `run_id` deduplication) -> Gold (`gold_deltavram_run_summary` aggregating throughput, peak VRAM, wattage, and energy efficiency per pipeline and mode).
- **Selective Stream Ingestion (`--streams`):** Added `--streams` CLI flag and validation (`parse_streams_arg`) so Auto Loader jobs can ingest individual telemetry streams (e.g., `deltavram_stream_runs`) without requiring empty placeholder directories.
- **Decoupled Databricks Asset Bundle (`databricks.yml`):** Separated CPU-only Medallion ETL (`subbit_medallion_job`, `Standard_DS3_v2`, `17.3.x-scala2.13`) from GPU ML compute (`deltavram_closed_loop_job` 2-task DAG: GPU `deltavram score` pinned to `deltavram@v0.2.0` -> CPU `ingest_deltavram_telemetry`).
- **Standalone CI Coverage:** Added `tests/test_deltavram_medallion.py` (idempotent re-run & deduplication checks) and `tests/test_bundle_config.py` (YAML bundle contract and `--streams` validation).

### Fixed
- **Deterministic Pre-Merge Deduplication:** Added `_dedup_for_merge()` in `_upsert_delta()` using `ROW_NUMBER()` ordered by `timestamp_utc DESC`, preventing `DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE` errors on idempotent re-runs with duplicate source keys.

## [0.1.0] - 2026-12-11

### Added
- **Medallion Telemetry ETL (`subbit_databricks.medallion_etl` / `subbit-dbx-etl`):** Dual-mode Bronze → Silver → Gold Delta Lake pipeline supporting both Databricks Auto Loader (`cloudFiles`, Unity Catalog Volumes, separated checkpoints) and local PySpark + Delta Lake execution.
- **Gold Analytics Tables:** Computes `gold_ptq_pareto` (Pareto-optimal BPW vs. PPL frontier per model and GPU), `gold_kernel_regressions` (latency regression detection above 10% over historical median), and `silver_e2e_decode_benchmarks` (weight and KV compression ratios).
- **PySpark Arrow-to-GPU Conduit (`subbit_databricks.arrow_conduit`):** Streams `pyarrow.RecordBatch` inputs via `DataFrame.mapInArrow` directly into worker-cached `subbit.FactorizedBinaryLinear` Triton layers.
- **Databricks Asset Bundle & Notebook:** Added `databricks.yml` (targeting DBR 17.3 LTS ML / 18 LTS ML GPU single-node clusters) and `notebooks/01_subbit_databricks_demo.py`.
- **Verification Suite:** Local PySpark 4.1.4 + Delta 4.4.1 unit tests verifying idempotent Delta MERGE semantics and numerical parity between `mapInArrow` GPU scoring and direct Triton execution on an RTX 3050.
