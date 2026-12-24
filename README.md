# subbit-databricks

[![CI](https://github.com/deltavram-org/subbit-databricks/actions/workflows/ci.yml/badge.svg)](https://github.com/deltavram-org/subbit-databricks/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Medallion%20ETL-00ADD8.svg)](https://delta.io/)
[![Apache Arrow](https://img.shields.io/badge/PySpark-mapInArrow%20GPU-E25A1C.svg)](https://spark.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Azure Databricks companion package for [`deltavram`](https://github.com/deltavram-org/deltavram) and [`subbit-runtime`](https://github.com/deltavram-org/subbit-runtime) providing Auto Loader Medallion telemetry pipelines, a PySpark `mapInArrow` GPU scoring conduit, and decoupled Databricks Asset Bundle deployment.**

`subbit-databricks` keeps all PySpark, Delta Lake, and Unity Catalog orchestration decoupled from the zero-JVM `deltavram` engine and `subbit-runtime` GPU kernel library so Databricks Runtime upgrades evolve independently on their own Semantic Versioning lifecycle.

## Architecture

```mermaid
flowchart LR
    DV["deltavram CLI (GPU SingleNode)<br/>train / score + subbit-runtime"] --> V["Unity Catalog Volume<br/>bronze/deltavram_stream_runs/*.jsonl"]
    T["subbit-runtime Benchmarks<br/>(Local RTX GPU or Azure GPU Cluster)"] --> V
    V --> B["Bronze Delta Tables<br/>(Auto Loader cloudFiles / Local Spark<br/>with Pre-Merge Deduplication)"]
    B --> S["Silver Delta Tables<br/>(Idempotent MERGE + Derived Ratios)"]
    S --> G1["gold_ptq_pareto<br/>(BPW vs. PPL Frontier)"]
    S --> G2["gold_kernel_regressions<br/>(>10% Latency Alerting)"]
    S --> G3["gold_deltavram_run_summary<br/>(Throughput, Peak VRAM, Energy, DLQ Rate)"]
    D["Delta Feature Table"] --> A["PySpark mapInArrow Conduit<br/>(Worker-Cached VRAM Weights)"]
    A --> K["subbit.FactorizedBinaryLinear<br/>(Fused Split-K Triton GPU Kernel)"]
    K --> O["Scored Arrow / Delta Output"]
```

## Compatibility Matrix

| `subbit-databricks` | `subbit-runtime` | Azure Databricks Runtime (DBR) | Local Dev Stack Verified |
|---|---|---|---|
| `0.2.x` | `0.4.x` – `0.5.x` | DBR 17.3 LTS (`17.3.x-scala2.13` CPU ETL / `17.3.x-gpu-ml-scala2.13` GPU ML) | PySpark 4.1.4 + Delta Lake 4.4.1 + RTX 3050 (WSL2) |

## Key Components

- **`subbit_databricks.medallion_etl` (`subbit-dbx-etl`):** Dual-mode Bronze -> Silver -> Gold Delta Lake pipeline (`--mode local` for local Spark/Delta testing, `--mode autoloader` for Databricks `cloudFiles` with separated Unity Catalog Volume checkpoints and `--streams` selective ingestion). Uses deterministic `ROW_NUMBER()` pre-merge deduplication so idempotent re-runs never collide on duplicate source keys. Produces:
  - `silver_deltavram_stream_runs` & `gold_deltavram_run_summary` (tracks `deltavram` throughput, constant peak VRAM, wattage, energy efficiency, and `quarantine_rate_pct` across `train`, `score_snapshot`, and `score_cdf` runs)
  - `silver_hf_ptq_runs` & `gold_ptq_pareto` (Pareto-optimal BPW vs. PPL frontier per model and GPU)
  - `silver_kernel_layer_benchmarks` & `gold_kernel_regressions` (flags runs exceeding historical median latency by more than 10%)
  - `silver_e2e_decode_benchmarks` (tracks linear weight and Latent KV cache compression ratios alongside CUDA Graph throughput)
- **`subbit_databricks.arrow_conduit`:** PySpark `DataFrame.mapInArrow` inference conduit that streams `pyarrow.RecordBatch` tensors directly into worker-cached `subbit.FactorizedBinaryLinear` layers (`spark.python.worker.reuse=true`) without materializing Pandas DataFrames in the hot loop.
- **`databricks.yml`:** Databricks Asset Bundle defining two decoupled workflows:
  - `subbit_medallion_job`: Standalone CPU single-node (`Standard_DS3_v2`, `17.3.x-scala2.13`) Auto Loader Medallion ETL across all streams.
  - `deltavram_closed_loop_job`: 2-task DAG that runs `deltavram score` on GPU compute (`Standard_NC8as_T4_v3`, `17.3.x-gpu-ml-scala2.13`) followed by CPU-only `subbit-dbx-etl --mode autoloader --streams deltavram_stream_runs`.
- **`notebooks/01_subbit_databricks_demo.py`:** Workspace notebook demonstrating Unity Catalog Volume ingestion and live GPU Arrow scoring.

## Verified Local Output (RTX 3050 Laptop GPU, Spark 4.1.4 + Delta 4.4.1)

### 1. `gold_deltavram_run_summary` (200k-Row `deltavram` Closed-Loop Benchmark)
Ingesting 6 live `deltavram` runs (`train`, `score_snapshot`, `score_cdf` for both `fp16` and `subbit`) via `subbit-dbx-etl --mode local`:

| `pipeline_name` | `mode` | `compression` | `total_rows` | `total_skipped_rows` | `avg_quarantine_rate_pct` | `avg_rows_per_sec` | `max_peak_vram_mb` | `total_energy_joules` | `avg_rows_per_joule` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `e2e_bench_fp16` | `train` | `fp16` | 199,795 | 0 | 0.0000 | 67,474.16 | 88.751 | 47.3237 | 4,221.88 |
| `e2e_bench_fp16` | `score_snapshot` | `fp16` | 200,000 | 0 | 0.0000 | 19,991.00 | 33.698 | 115.9422 | 1,725.00 |
| `e2e_bench_fp16` | `score_cdf` | `fp16` | 25,000 | 50 | 0.1996 | 13,089.97 | 33.698 | 8.6249 | 2,898.58 |
| `e2e_bench_subbit` | `train` | `subbit` | 199,795 | 0 | 0.0000 | 86,218.70 | 237.124 | 35.0770 | 5,695.89 |
| `e2e_bench_subbit` | `score_snapshot` | `subbit` | 200,000 | 0 | 0.0000 | 19,692.80 | 49.588 | 114.2651 | 1,750.32 |
| `e2e_bench_subbit` | `score_cdf` | `subbit` | 25,000 | 50 | 0.1996 | 14,583.78 | 49.588 | 8.5026 | 2,940.28 |

### 2. `subbit-runtime` LLM PTQ & Kernel Telemetry
- **`gold_ptq_pareto`:** `Qwen/Qwen2.5-1.5B-Instruct` (`littlebit`, `rank=512`) — **`0.4472 BPW`** (**`35.78x`** linear compression), `591.82 MB` peak VRAM, `13.672 tok/s`, `is_pareto_optimal=true`.
- **`gold_kernel_regressions`:** 9 layer/method rows (`8B Attn`, `8B MLP`, `70B MLP` across `FP16`, `littlebit`, `nanoquant`), `0` regressions.
- **`silver_e2e_decode_benchmarks`:** `0.2093 BPW`, **`76.46x`** weight compression, **`8.0x`** Latent KV compression, **`168.8 tok/s`** CUDA Graph decode (`15.42 MB` VRAM).
- **`test_mapinarrow_gpu_conduit_matches_direct_triton`:** Arrow-streamed GPU output matches direct `FactorizedBinaryLinear` Triton inference within `atol=1e-2, rtol=1e-2`.

## Local Development & Testing (No Azure Account Required)

Requires Java 17 or 21 and a local checkout of `subbit-runtime` (or `subbit-runtime>=0.4.0`).

```bash
git clone [https://github.com/deltavram-org/subbit-databricks.git](https://github.com/deltavram-org/subbit-databricks.git)
cd subbit-databricks
python3 -m venv .venv
source .venv/bin/activate

# Link local subbit-runtime (or install from GitHub tag v0.4.0)
pip install -e ../subbit-runtime
pip install -e ".[local]"

# Run Medallion ETL, bundle contract, and Arrow-to-GPU Triton tests
SPARK_LOCAL_IP=127.0.0.1 TRITON_DEFAULT_FP_FUSION=1 pytest -v

# Run Medallion ETL on local telemetry logs (all streams or a single stream)
SPARK_LOCAL_IP=127.0.0.1 subbit-dbx-etl \
  --mode local \
  --streams deltavram_stream_runs \
  --bronze-root /tmp/deltavram_bench_e2e/bronze_telemetry \
  --lakehouse-root ./local_lakehouse
```

## Deploying to Azure Databricks (Asset Bundle)

1. Authenticate with the Databricks CLI (`databricks auth login --host https://<your-workspace>.azuredatabricks.net`).
2. Upload your `pipeline.yaml` (and optional local telemetry drops) to your Unity Catalog Volume:
   ```bash
   databricks fs cp ../deltavram/examples/pipeline.yaml dbfs:/Volumes/main/subbit_telemetry/artifacts/configs/pipeline.yaml
   ```
3. Validate, deploy, and trigger either job:
   ```bash
   databricks bundle validate
   databricks bundle deploy --target dev

   # Run standalone CPU Medallion ETL across all telemetry streams
   databricks bundle run subbit_medallion_job --target dev

   # Or run the decoupled 2-task GPU scoring -> CPU Medallion ETL DAG
   databricks bundle run deltavram_closed_loop_job --target dev
   ```

## License

MIT
