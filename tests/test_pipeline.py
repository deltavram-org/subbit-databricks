from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from subbit.layers import FactorizedBinaryLinear
from subbit.telemetry import emit_telemetry_record
from subbit_databricks.arrow_conduit import save_packed_linear, score_dataframe_arrow_gpu
from subbit_databricks.medallion_etl import create_local_delta_spark, run_medallion_pipeline


@pytest.fixture(scope="module")
def spark():
    session = create_local_delta_spark(app_name="subbit-databricks-tests", threads=1)
    yield session
    session.stop()


def test_medallion_etl_pareto_and_regressions(spark, tmp_path):
    bronze_dir = tmp_path / "bronze"
    lakehouse_dir = tmp_path / "lakehouse"

    # Emit 3 PTQ runs: r1 (0.45 BPW, 586 PPL) & r2 (0.76 BPW, 425 PPL) are Pareto-optimal;
    # r3 (0.85 BPW, 490 PPL) is dominated by r2.
    emit_telemetry_record(
        record_type="hf_ptq_runs",
        output_dir=bronze_dir,
        run_id="ptq_r1",
        metrics={
            "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "mode": "littlebit",
            "rank": 512,
            "orig_linear_mb": 2499.1,
            "packed_linear_mb": 69.8,
            "overall_decoder_bpw": 0.45,
            "fp16_ppl": 15.07,
            "subbit_ppl": 586.83,
            "subbit_tok_s": 13.67,
            "subbit_peak_vram_mb": 591.8,
        },
    )
    emit_telemetry_record(
        record_type="hf_ptq_runs",
        output_dir=bronze_dir,
        run_id="ptq_r2",
        metrics={
            "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "mode": "littlebit",
            "rank": 768,
            "orig_linear_mb": 2499.1,
            "packed_linear_mb": 118.0,
            "overall_decoder_bpw": 0.76,
            "fp16_ppl": 15.07,
            "subbit_ppl": 425.40,
            "subbit_tok_s": 12.90,
            "subbit_peak_vram_mb": 640.0,
        },
    )
    emit_telemetry_record(
        record_type="hf_ptq_runs",
        output_dir=bronze_dir,
        run_id="ptq_r3_dominated",
        metrics={
            "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "mode": "nanoquant",
            "rank": 896,
            "orig_linear_mb": 2499.1,
            "packed_linear_mb": 132.0,
            "overall_decoder_bpw": 0.85,
            "fp16_ppl": 15.07,
            "subbit_ppl": 490.00,
            "subbit_tok_s": 12.10,
            "subbit_peak_vram_mb": 660.0,
        },
    )

    # Emit 3 kernel benchmarks where k3 regresses >10% above median (0.145 ms)
    for rid, lat in [("k1", 0.144), ("k2", 0.145), ("k3_slow", 0.190)]:
        emit_telemetry_record(
            record_type="kernel_layer_benchmarks",
            output_dir=bronze_dir,
            run_id=rid,
            metrics={
                "layer_label": "8B MLP 4096->14336",
                "method": "littlebit",
                "latency_ms": lat,
            },
        )

    counts_1 = run_medallion_pipeline(
        spark=spark, mode="local", bronze_root=bronze_dir, lakehouse_root=lakehouse_dir
    )
    # Run twice to confirm Delta MERGE idempotency
    counts_2 = run_medallion_pipeline(
        spark=spark, mode="local", bronze_root=bronze_dir, lakehouse_root=lakehouse_dir
    )
    assert counts_1 == counts_2
    assert counts_2["silver_hf_ptq_runs"] == 3
    assert counts_2["gold_ptq_pareto"] == 3
    assert counts_2["gold_kernel_regressions"] == 3

    pareto_rows = {
        r["run_id"]: r
        for r in spark.read.format("delta").load(str(lakehouse_dir / "gold" / "ptq_pareto")).collect()
    }
    assert pareto_rows["ptq_r1"]["is_pareto_optimal"] is True
    assert pareto_rows["ptq_r2"]["is_pareto_optimal"] is True
    assert pareto_rows["ptq_r3_dominated"]["is_pareto_optimal"] is False
    assert pareto_rows["ptq_r1"]["compression_ratio"] == pytest.approx(35.8, abs=0.1)

    reg_rows = {
        r["run_id"]: r
        for r in spark.read.format("delta").load(str(lakehouse_dir / "gold" / "kernel_regressions")).collect()
    }
    assert reg_rows["k1"]["is_regression"] is False
    assert reg_rows["k2"]["is_regression"] is False
    assert reg_rows["k3_slow"]["is_regression"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton subbit layer")
def test_mapinarrow_gpu_conduit_matches_direct_triton(spark, tmp_path):
    torch.manual_seed(7)
    in_dim, out_dim, rank = 256, 256, 64

    dense = nn.Linear(in_dim, out_dim, bias=True, device="cuda", dtype=torch.float16)
    packed = FactorizedBinaryLinear.from_dense_svd(dense, rank=rank, mode="littlebit")
    ckpt_dir = save_packed_linear(packed, tmp_path / "packed_layer")

    x = torch.randn(6, in_dim, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        expected = packed(x).float().cpu()

    # Release driver GPU cache before Spark Python worker opens CUDA context
    del dense, packed
    torch.cuda.empty_cache()

    rows = [(i, x[i].float().cpu().tolist()) for i in range(x.shape[0])]
    in_df = spark.createDataFrame(rows, schema="row_id LONG, features ARRAY<FLOAT>").repartition(2)

    scored_df = score_dataframe_arrow_gpu(in_df, artifact_dir=ckpt_dir, device="cuda")
    results = sorted(scored_df.collect(), key=lambda r: r["row_id"])

    assert len(results) == 6
    actual = torch.tensor([r["projection"] for r in results], dtype=torch.float32)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    assert all(r["batch_latency_ms"] >= 0.0 for r in results)
