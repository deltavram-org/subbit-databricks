from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from pyspark.sql import DataFrame
from pyspark.sql.types import ArrayType, DoubleType, FloatType, LongType, StructField, StructType
from safetensors.torch import load_file, save_file

from subbit.layers import FactorizedBinaryLinear

# Worker-local VRAM cache: persists across partitions when spark.python.worker.reuse=true
_WORKER_LAYER_CACHE: dict[tuple[str, str], FactorizedBinaryLinear] = {}


def save_packed_linear(layer: FactorizedBinaryLinear, artifact_dir: str | Path) -> Path:
    """Persist a packed FactorizedBinaryLinear checkpoint + metadata JSON for Spark workers."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()}
    save_file(tensors, str(out_dir / "layer.safetensors"))
    meta = {
        "in_features": int(layer.in_features),
        "out_features": int(layer.out_features),
        "rank": int(layer.rank),
        "mode": str(layer.mode),
        "bias": layer.bias is not None,
    }
    (out_dir / "layer_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def load_packed_linear(artifact_dir: str | Path, device: str | None = None) -> FactorizedBinaryLinear:
    """Load a packed FactorizedBinaryLinear onto GPU (or CPU fallback) with worker caching."""
    resolved = str(Path(artifact_dir).resolve())
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (resolved, target_device)

    cached = _WORKER_LAYER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    meta = json.loads((Path(resolved) / "layer_config.json").read_text(encoding="utf-8"))
    layer = FactorizedBinaryLinear(
        in_features=meta["in_features"],
        out_features=meta["out_features"],
        rank=meta["rank"],
        mode=meta["mode"],
        bias=meta["bias"],
        device=target_device,
        init_random=False,
    )
    state = load_file(str(Path(resolved) / "layer.safetensors"), device=target_device)
    layer.load_state_dict(state, strict=True)
    layer.eval()
    _WORKER_LAYER_CACHE[cache_key] = layer
    return layer


ARROW_OUTPUT_SCHEMA = StructType(
    [
        StructField("row_id", LongType(), nullable=False),
        StructField("projection", ArrayType(FloatType(), containsNull=False), nullable=False),
        StructField("output_l2_norm", FloatType(), nullable=False),
        StructField("batch_latency_ms", DoubleType(), nullable=False),
    ]
)


def score_dataframe_arrow_gpu(
    df: DataFrame,
    artifact_dir: str | Path,
    id_col: str = "row_id",
    features_col: str = "features",
    device: str | None = None,
) -> DataFrame:
    """
    Zero-Pandas PySpark mapInArrow conduit: streams Arrow RecordBatches directly into
    a VRAM-cached subbit.FactorizedBinaryLinear layer and returns Arrow RecordBatches.
    """
    resolved_dir = str(Path(artifact_dir).resolve())

    def _score_batches(batch_iter: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
        layer = load_packed_linear(resolved_dir, device=device)
        in_dim = layer.in_features
        out_dim = layer.out_features
        dev = layer.g.device
        use_cuda = dev.type == "cuda"

        for batch in batch_iter:
            n_rows = batch.num_rows
            if n_rows == 0:
                continue

            row_ids = batch.column(id_col).cast(pa.int64())
            feat_col = batch.column(features_col)
            flat_vals = np.asarray(feat_col.values.to_numpy(zero_copy_only=False), dtype=np.float16)
            x_np = np.ascontiguousarray(flat_vals.reshape(n_rows, in_dim))

            t0 = time.perf_counter()
            with torch.inference_mode():
                x_t = torch.from_numpy(x_np).to(device=dev, dtype=torch.float16, non_blocking=use_cuda)
                y_t = layer(x_t)
                if use_cuda:
                    torch.cuda.synchronize(dev)
                y_f32 = y_t.float()
                norms_np = torch.linalg.vector_norm(y_f32, dim=-1).cpu().numpy().astype(np.float32)
                out_np = np.ascontiguousarray(y_f32.cpu().numpy(), dtype=np.float32)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            offsets = pa.array(np.arange(0, (n_rows + 1) * out_dim, out_dim, dtype=np.int32), type=pa.int32())
            proj_arr = pa.ListArray.from_arrays(offsets, pa.array(out_np.reshape(-1), type=pa.float32()))
            norm_arr = pa.array(norms_np, type=pa.float32())
            lat_arr = pa.array(np.full(n_rows, elapsed_ms, dtype=np.float64), type=pa.float64())

            yield pa.RecordBatch.from_arrays(
                [row_ids, proj_arr, norm_arr, lat_arr],
                names=["row_id", "projection", "output_l2_norm", "batch_latency_ms"],
            )

    return df.select(id_col, features_col).mapInArrow(_score_batches, schema=ARROW_OUTPUT_SCHEMA)
