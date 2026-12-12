from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def create_local_delta_spark(app_name: str = "subbit-databricks-local", threads: int = 2) -> SparkSession:
    """Create a local PySpark + Delta Lake session wired to the active virtualenv Python."""
    from delta import configure_spark_with_delta_pip

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{threads}]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.python.worker.reuse", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def _resolve_local_source(bronze_root: Path, record_type: str) -> str | None:
    """Support both partitioned directories (<root>/<type>/dt=.../*.jsonl) and legacy flat files."""
    dir_path = bronze_root / record_type
    if dir_path.is_dir() and any(dir_path.rglob("*.jsonl")):
        return str(dir_path)
    flat_file = bronze_root / f"{record_type}.jsonl"
    if flat_file.is_file():
        return str(flat_file)
    return None


def _read_bronze_local(spark: SparkSession, source_path: str) -> DataFrame:
    return (
        spark.read.option("recursiveFileLookup", "true")
        .option("pathGlobFilter", "*.jsonl")
        .json(source_path)
        .withColumn("_source_file", F.input_file_name())
        .withColumn("_ingested_at_utc", F.current_timestamp())
    )


def _ingest_bronze_autoloader(
    spark: SparkSession,
    source_path: str,
    target_table: str,
    checkpoint_dir: str,
    schema_dir: str,
) -> DataFrame:
    """Incremental Databricks Auto Loader (cloudFiles) ingestion with separated checkpoints."""
    stream_df = (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.schemaLocation", schema_dir)
        .option("cloudFiles.inferColumnTypes", "true")
        .option("pathGlobFilter", "*.jsonl")
        .load(source_path)
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at_utc", F.current_timestamp())
    )
    query = (
        stream_df.writeStream.format("delta")
        .option("checkpointLocation", checkpoint_dir)
        .option("mergeSchema", "true")
        .trigger(availableNow=True)
        .toTable(target_table)
    )
    query.awaitTermination()
    return spark.table(target_table)


def _upsert_delta(
    spark: SparkSession,
    df: DataFrame,
    target: str,
    merge_keys: list[str],
    is_table: bool,
) -> None:
    """Idempotently merge into an existing Delta path/table, or create it on first run."""
    exists = spark.catalog.tableExists(target) if is_table else DeltaTable.isDeltaTable(spark, target)
    if not exists:
        writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
        if is_table:
            writer.saveAsTable(target)
        else:
            writer.save(target)
        return

    delta_tbl = DeltaTable.forName(spark, target) if is_table else DeltaTable.forPath(spark, target)
    cond = " AND ".join(f"t.`{k}` = s.`{k}`" for k in merge_keys)
    (
        delta_tbl.alias("t")
        .merge(df.alias("s"), cond)
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )


def _overwrite_delta(df: DataFrame, target: str, is_table: bool) -> None:
    writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if is_table:
        writer.saveAsTable(target)
    else:
        writer.save(target)


def _normalize_kernel_df(df: DataFrame) -> DataFrame:
    """Normalize kernel benchmark schemas to canonical `layer_label`."""
    cols = set(df.columns)
    if "layer_label" not in cols:
        if "layer_shape" in cols:
            df = df.withColumn("layer_label", F.col("layer_shape").cast("string"))
        elif {"in_features", "out_features"}.issubset(cols):
            df = df.withColumn("layer_label", F.concat_ws("->", F.col("in_features"), F.col("out_features")))
        else:
            df = df.withColumn("layer_label", F.lit("unknown"))
    return df.withColumn("latency_ms", F.col("latency_ms").cast("double"))


def build_silver_hf_ptq(bronze_df: DataFrame) -> DataFrame:
    """Deduplicate PTQ runs by run_id and derive compression and perplexity ratios."""
    w_latest = Window.partitionBy("run_id").orderBy(F.col("timestamp_utc").desc())
    df = (
        bronze_df.filter(F.col("run_id").isNotNull())
        .withColumn("_rn", F.row_number().over(w_latest))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )
    for num_col in ("orig_linear_mb", "packed_linear_mb", "overall_decoder_bpw", "subbit_ppl", "fp16_ppl"):
        if num_col in df.columns:
            df = df.withColumn(num_col, F.col(num_col).cast("double"))
        else:
            df = df.withColumn(num_col, F.lit(None).cast("double"))

    return df.withColumn(
        "compression_ratio",
        F.when(F.col("packed_linear_mb") > 0, F.round(F.col("orig_linear_mb") / F.col("packed_linear_mb"), 2)),
    ).withColumn(
        "ppl_ratio_vs_fp16",
        F.when(
            F.col("fp16_ppl").isNotNull() & (F.col("fp16_ppl") > 0),
            F.round(F.col("subbit_ppl") / F.col("fp16_ppl"), 3),
        ),
    )


def build_gold_ptq_pareto(silver_df: DataFrame) -> DataFrame:
    """Compute Pareto-optimal (lower BPW, lower PPL) frontier per base_model and GPU."""
    valid = silver_df.filter(
        F.col("overall_decoder_bpw").isNotNull() & F.col("subbit_ppl").isNotNull()
    )
    w_frontier = (
        Window.partitionBy("base_model", "gpu_name")
        .orderBy(F.col("overall_decoder_bpw").asc(), F.col("subbit_ppl").asc(), F.col("timestamp_utc").asc())
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    w_rank = Window.partitionBy("base_model", "gpu_name").orderBy(
        F.col("overall_decoder_bpw").asc(), F.col("subbit_ppl").asc()
    )
    return (
        valid.withColumn("_prev_min_ppl", F.min("subbit_ppl").over(w_frontier))
        .withColumn(
            "is_pareto_optimal",
            F.col("_prev_min_ppl").isNull() | (F.col("subbit_ppl") < F.col("_prev_min_ppl")),
        )
        .withColumn("bpw_rank", F.row_number().over(w_rank))
        .drop("_prev_min_ppl")
        .select(
            "run_id",
            "timestamp_utc",
            "base_model",
            "gpu_name",
            "mode",
            "rank",
            "overall_decoder_bpw",
            "compression_ratio",
            "subbit_ppl",
            "fp16_ppl",
            "ppl_ratio_vs_fp16",
            "subbit_peak_vram_mb",
            "subbit_tok_s",
            "bpw_rank",
            "is_pareto_optimal",
        )
    )


def build_silver_kernel_benchmarks(bronze_df: DataFrame) -> DataFrame:
    """Deduplicate kernel benchmarks by (run_id, layer_label, method)."""
    df = _normalize_kernel_df(bronze_df)
    keys = ["run_id", "layer_label", "method"]
    w_latest = Window.partitionBy(*keys).orderBy(F.col("timestamp_utc").desc())
    return (
        df.filter(F.col("run_id").isNotNull())
        .withColumn("_rn", F.row_number().over(w_latest))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )


def build_gold_kernel_regressions(
    silver_df: DataFrame, regression_threshold: float = 1.10
) -> DataFrame:
    """Flag kernel runs whose latency exceeds the historical median by >10%."""
    baselines = silver_df.groupBy("gpu_name", "layer_label", "method").agg(
        F.expr("percentile_approx(latency_ms, 0.5)").alias("baseline_median_ms"),
        F.count("*").alias("sample_count"),
    )
    return (
        silver_df.join(baselines, on=["gpu_name", "layer_label", "method"], how="inner")
        .withColumn(
            "latency_ratio",
            F.when(F.col("baseline_median_ms") > 0, F.round(F.col("latency_ms") / F.col("baseline_median_ms"), 4)),
        )
        .withColumn(
            "is_regression",
            F.col("latency_ms") > (F.col("baseline_median_ms") * F.lit(regression_threshold)),
        )
        .select(
            "run_id",
            "timestamp_utc",
            "git_sha",
            "gpu_name",
            "layer_label",
            "method",
            "latency_ms",
            "baseline_median_ms",
            "latency_ratio",
            "sample_count",
            "is_regression",
        )
    )


def build_silver_e2e_decode(bronze_df: DataFrame) -> DataFrame:
    """Deduplicate end-to-end decode benchmarks by (run_id, cuda_graph) and compute compression ratios."""
    df = bronze_df
    if "cuda_graph" not in df.columns:
        df = df.withColumn("cuda_graph", F.lit(False))
    w_latest = Window.partitionBy("run_id", "cuda_graph").orderBy(F.col("timestamp_utc").desc())
    df = (
        df.filter(F.col("run_id").isNotNull())
        .withColumn("_rn", F.row_number().over(w_latest))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )
    return df.withColumn(
        "weight_compression_ratio",
        F.when(F.col("packed_linear_mb") > 0, F.round(F.col("equivalent_fp16_mb") / F.col("packed_linear_mb"), 2)),
    ).withColumn(
        "kv_compression_ratio",
        F.when(F.col("latent_kv_mb") > 0, F.round(F.col("standard_kv_mb") / F.col("latent_kv_mb"), 2)),
    )


def run_medallion_pipeline(
    spark: SparkSession,
    mode: str,
    bronze_root: str | Path,
    lakehouse_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    catalog: str = "main",
    schema: str = "subbit_telemetry",
) -> dict[str, int]:
    """Execute Bronze -> Silver -> Gold Medallion ETL for all present telemetry record types."""
    is_uc = mode == "autoloader"
    bronze_base = Path(bronze_root)
    counts: dict[str, int] = {}

    if is_uc:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
        if checkpoint_root is None:
            raise ValueError("--checkpoint-root is required when --mode autoloader")

    def _dest(layer: str, name: str) -> str:
        if is_uc:
            return f"{catalog}.{schema}.{layer}_{name}"
        assert lakehouse_root is not None
        return str(Path(lakehouse_root) / layer / name)

    # 1. Hugging Face PTQ runs -> Silver + Gold Pareto
    if is_uc:
        src = f"{str(bronze_root).rstrip('/')}/hf_ptq_runs"
        ckpt = f"{str(checkpoint_root).rstrip('/')}/bronze_hf_ptq_runs"
        sch = f"{str(checkpoint_root).rstrip('/')}/_schemas/bronze_hf_ptq_runs"
        bronze_ptq = _ingest_bronze_autoloader(spark, src, _dest("bronze", "hf_ptq_runs"), ckpt, sch)
    else:
        local_src = _resolve_local_source(bronze_base, "hf_ptq_runs")
        bronze_ptq = _read_bronze_local(spark, local_src) if local_src else None
        if bronze_ptq is not None:
            _upsert_delta(spark, bronze_ptq, _dest("bronze", "hf_ptq_runs"), ["run_id"], is_table=False)

    if bronze_ptq is not None and bronze_ptq.head(1):
        silver_ptq = build_silver_hf_ptq(bronze_ptq)
        _upsert_delta(spark, silver_ptq, _dest("silver", "hf_ptq_runs"), ["run_id"], is_table=is_uc)
        silver_read = (
            spark.table(_dest("silver", "hf_ptq_runs"))
            if is_uc
            else spark.read.format("delta").load(_dest("silver", "hf_ptq_runs"))
        )
        gold_pareto = build_gold_ptq_pareto(silver_read)
        _overwrite_delta(gold_pareto, _dest("gold", "ptq_pareto"), is_table=is_uc)
        counts["silver_hf_ptq_runs"] = silver_read.count()
        counts["gold_ptq_pareto"] = gold_pareto.count()

    # 2. Kernel layer benchmarks -> Silver + Gold Regressions
    if is_uc:
        src = f"{str(bronze_root).rstrip('/')}/kernel_layer_benchmarks"
        ckpt = f"{str(checkpoint_root).rstrip('/')}/bronze_kernel_layer_benchmarks"
        sch = f"{str(checkpoint_root).rstrip('/')}/_schemas/bronze_kernel_layer_benchmarks"
        bronze_kern = _ingest_bronze_autoloader(spark, src, _dest("bronze", "kernel_layer_benchmarks"), ckpt, sch)
    else:
        local_src = _resolve_local_source(bronze_base, "kernel_layer_benchmarks")
        bronze_kern = _normalize_kernel_df(_read_bronze_local(spark, local_src)) if local_src else None
        if bronze_kern is not None:
            _upsert_delta(
                spark,
                bronze_kern,
                _dest("bronze", "kernel_layer_benchmarks"),
                ["run_id", "layer_label", "method"],
                is_table=False,
            )

    if bronze_kern is not None and bronze_kern.head(1):
        silver_kern = build_silver_kernel_benchmarks(bronze_kern)
        _upsert_delta(
            spark,
            silver_kern,
            _dest("silver", "kernel_layer_benchmarks"),
            ["run_id", "layer_label", "method"],
            is_table=is_uc,
        )
        silver_k_read = (
            spark.table(_dest("silver", "kernel_layer_benchmarks"))
            if is_uc
            else spark.read.format("delta").load(_dest("silver", "kernel_layer_benchmarks"))
        )
        gold_reg = build_gold_kernel_regressions(silver_k_read)
        _overwrite_delta(gold_reg, _dest("gold", "kernel_regressions"), is_table=is_uc)
        counts["silver_kernel_layer_benchmarks"] = silver_k_read.count()
        counts["gold_kernel_regressions"] = gold_reg.count()

    # 3. End-to-end decode benchmarks -> Bronze + Silver
    if is_uc:
        src = f"{str(bronze_root).rstrip('/')}/e2e_decode_benchmarks"
        ckpt = f"{str(checkpoint_root).rstrip('/')}/bronze_e2e_decode_benchmarks"
        sch = f"{str(checkpoint_root).rstrip('/')}/_schemas/bronze_e2e_decode_benchmarks"
        bronze_e2e = _ingest_bronze_autoloader(spark, src, _dest("bronze", "e2e_decode_benchmarks"), ckpt, sch)
    else:
        local_src = _resolve_local_source(bronze_base, "e2e_decode_benchmarks")
        bronze_e2e = _read_bronze_local(spark, local_src) if local_src else None
        if bronze_e2e is not None:
            if "cuda_graph" not in bronze_e2e.columns:
                bronze_e2e = bronze_e2e.withColumn("cuda_graph", F.lit(False))
            _upsert_delta(
                spark,
                bronze_e2e,
                _dest("bronze", "e2e_decode_benchmarks"),
                ["run_id", "cuda_graph"],
                is_table=False,
            )

    if bronze_e2e is not None and bronze_e2e.head(1):
        silver_e2e = build_silver_e2e_decode(bronze_e2e)
        _upsert_delta(
            spark,
            silver_e2e,
            _dest("silver", "e2e_decode_benchmarks"),
            ["run_id", "cuda_graph"],
            is_table=is_uc,
        )
        silver_e2e_read = (
            spark.table(_dest("silver", "e2e_decode_benchmarks"))
            if is_uc
            else spark.read.format("delta").load(_dest("silver", "e2e_decode_benchmarks"))
        )
        counts["silver_e2e_decode_benchmarks"] = silver_e2e_read.count()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="subbit-databricks Bronze/Silver/Gold Medallion ETL")
    parser.add_argument("--mode", choices=["local", "autoloader"], default="local")
    parser.add_argument("--bronze-root", required=True, help="Directory or Unity Catalog Volume root with JSONL telemetry")
    parser.add_argument("--lakehouse-root", default="local_lakehouse", help="Local Delta output directory (--mode local)")
    parser.add_argument("--checkpoint-root", default=None, help="Separated Auto Loader checkpoint root (--mode autoloader)")
    parser.add_argument("--catalog", default="main")
    parser.add_argument("--schema", default="subbit_telemetry")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.getOrCreate()
        if args.mode == "autoloader"
        else create_local_delta_spark()
    )
    try:
        counts = run_medallion_pipeline(
            spark=spark,
            mode=args.mode,
            bronze_root=args.bronze_root,
            lakehouse_root=args.lakehouse_root,
            checkpoint_root=args.checkpoint_root,
            catalog=args.catalog,
            schema=args.schema,
        )
        print("Medallion ETL complete:", counts)
        if args.mode == "local":
            root = Path(args.lakehouse_root)
            if "gold_ptq_pareto" in counts:
                print("\n--- gold_ptq_pareto ---")
                spark.read.format("delta").load(str(root / "gold" / "ptq_pareto")).show(truncate=False)
            if "gold_kernel_regressions" in counts:
                print("\n--- gold_kernel_regressions ---")
                spark.read.format("delta").load(str(root / "gold" / "kernel_regressions")).show(truncate=False)
            if "silver_e2e_decode_benchmarks" in counts:
                print("\n--- silver_e2e_decode_benchmarks ---")
                (
                    spark.read.format("delta")
                    .load(str(root / "silver" / "e2e_decode_benchmarks"))
                    .select(
                        "run_id",
                        "cuda_graph",
                        "effective_bpw",
                        "weight_compression_ratio",
                        "kv_compression_ratio",
                        "ttft_ms",
                        "decode_tok_s",
                        "vram_allocated_mb",
                    )
                    .show(truncate=False)
                )
    finally:
        if args.mode == "local":
            spark.stop()


if __name__ == "__main__":
    main()
