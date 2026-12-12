# Changelog

All notable changes to `subbit-databricks` are documented in this file.

## [0.1.0] - 2026-12-11

### Added
- **Medallion Telemetry ETL (`subbit_databricks.medallion_etl` / `subbit-dbx-etl`):** Dual-mode Bronze → Silver → Gold Delta Lake pipeline supporting both Databricks Auto Loader (`cloudFiles`, Unity Catalog Volumes, separated checkpoints) and local PySpark + Delta Lake execution.
- **Gold Analytics Tables:** Computes `gold_ptq_pareto` (Pareto-optimal BPW vs. PPL frontier per model and GPU), `gold_kernel_regressions` (latency regression detection above 10% over historical median), and `silver_e2e_decode_benchmarks` (weight and KV compression ratios).
- **PySpark Arrow-to-GPU Conduit (`subbit_databricks.arrow_conduit`):** Streams `pyarrow.RecordBatch` inputs via `DataFrame.mapInArrow` directly into worker-cached `subbit.FactorizedBinaryLinear` Triton layers.
- **Databricks Asset Bundle & Notebook:** Added `databricks.yml` (targeting DBR 17.3 LTS ML / 18 LTS ML GPU single-node clusters) and `notebooks/01_subbit_databricks_demo.py`.
- **Verification Suite:** Local PySpark 4.1.4 + Delta 4.4.1 unit tests verifying idempotent Delta MERGE semantics and numerical parity between `mapInArrow` GPU scoring and direct Triton execution on an RTX 3050.
