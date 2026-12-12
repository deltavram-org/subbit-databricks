# Databricks notebook source
# MAGIC %md
# MAGIC # subbit-databricks: Medallion Telemetry ETL & Arrow-to-GPU Conduit
# MAGIC Runs on Azure Databricks GPU ML clusters (DBR 17.3 LTS ML or 18 LTS ML).

# COMMAND ----------

# Widgets for Unity Catalog coordinates
dbutils.widgets.text("catalog", "main", "Catalog")
dbutils.widgets.text("schema", "subbit_telemetry", "Schema")
dbutils.widgets.text("volume_root", "/Volumes/main/subbit_telemetry/artifacts", "UC Volume Root")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume_root = dbutils.widgets.get("volume_root")

# COMMAND ----------

from subbit_databricks.medallion_etl import run_medallion_pipeline

counts = run_medallion_pipeline(
    spark=spark,
    mode="autoloader",
    bronze_root=f"{volume_root}/bronze",
    checkpoint_root=f"{volume_root}/_checkpoints",
    catalog=catalog,
    schema=schema,
)
print("Auto Loader Medallion ETL counts:", counts)

# COMMAND ----------

display(spark.table(f"{catalog}.{schema}.gold_ptq_pareto"))

# COMMAND ----------

display(spark.table(f"{catalog}.{schema}.gold_kernel_regressions"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## PySpark `mapInArrow` GPU Scoring Demo
# MAGIC Compresses a linear layer with `subbit-runtime`, saves it to the Unity Catalog Volume,
# MAGIC and streams Arrow RecordBatches directly onto the GPU worker.

# COMMAND ----------

import torch
import torch.nn as nn
from subbit.layers import FactorizedBinaryLinear
from subbit_databricks.arrow_conduit import save_packed_linear, score_dataframe_arrow_gpu

in_dim, out_dim, rank = 512, 512, 128
dense = nn.Linear(in_dim, out_dim, bias=True, device="cuda", dtype=torch.float16)
packed = FactorizedBinaryLinear.from_dense_svd(dense, rank=rank, mode="littlebit")

ckpt_dir = f"{volume_root}/checkpoints/demo_layer_512"
save_packed_linear(packed, ckpt_dir)

x = torch.randn(32, in_dim, dtype=torch.float32)
rows = [(i, x[i].tolist()) for i in range(x.shape[0])]
in_df = spark.createDataFrame(rows, schema="row_id LONG, features ARRAY<FLOAT>").repartition(2)

scored_df = score_dataframe_arrow_gpu(in_df, artifact_dir=ckpt_dir, device="cuda")
display(scored_df.select("row_id", "output_l2_norm", "batch_latency_ms"))
