from __future__ import annotations

import json
from pathlib import Path

import pytest

from subbit_databricks.medallion_etl import create_local_delta_spark, run_medallion_pipeline


def _sample_record(
    *,
    run_id: str,
    timestamp_utc: str,
    mode: str,
    rows: int,
    skipped_rows: int,
    rows_per_sec: float,
    peak_vram_mb: float,
    energy_joules: float | None,
) -> dict[str, object]:
    return {
        "record_type": "deltavram_stream_run",
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "deltavram_version": "0.1.0",
        "python_version": "3.12.3",
        "torch_version": "2.6.0",
        "cuda_version": "12.4",
        "host_os": "Linux",
        "gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
        "gpu_sm_count": 16,
        "gpu_vram_gb": 4.295,
        "mode": mode,
        "read_engine": "deltavram_ring_buffer",
        "table_uri": "./lake/features_delta",
        "start_version": 0,
        "end_version": 1,
        "batches": 2,
        "rows": rows,
        "skipped_rows": skipped_rows,
        "wall_ms": 100.0,
        "rows_per_sec": rows_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "avg_power_watts": 35.0 if energy_joules is not None else None,
        "max_power_watts": 42.0 if energy_joules is not None else None,
        "energy_joules": energy_joules,
        "rows_per_joule": (rows / energy_joules) if energy_joules else None,
        "power_source": "nvml" if energy_joules is not None else "unavailable",
        "extra": {
            "pipeline_name": "generic_pipeline_v1",
            "stage": "score" if mode.startswith("score") else "train",
            "compression": "subbit",
        },
    }


def test_medallion_deltavram_runs_dedup_and_idempotency(tmp_path: Path) -> None:
    bronze_root = tmp_path / "bronze"
    dv_dir = bronze_root / "deltavram_stream_runs"
    dv_dir.mkdir(parents=True)
    lakehouse_root = tmp_path / "lakehouse"

    records = [
        _sample_record(
            run_id="run_train_1",
            timestamp_utc="2026-12-24T10:00:00+00:00",
            mode="train",
            rows=256,
            skipped_rows=0,
            rows_per_sec=2560.0,
            peak_vram_mb=140.5,
            energy_joules=3.5,
        ),
        # Older duplicate of run_score_1 that Silver must deduplicate away
        _sample_record(
            run_id="run_score_1",
            timestamp_utc="2026-12-24T10:01:00+00:00",
            mode="score_cdf",
            rows=10,
            skipped_rows=0,
            rows_per_sec=100.0,
            peak_vram_mb=90.0,
            energy_joules=1.0,
        ),
        _sample_record(
            run_id="run_score_1",
            timestamp_utc="2026-12-24T10:02:00+00:00",
            mode="score_cdf",
            rows=18,
            skipped_rows=2,
            rows_per_sec=1800.0,
            peak_vram_mb=120.25,
            energy_joules=2.0,
        ),
        _sample_record(
            run_id="run_score_2",
            timestamp_utc="2026-12-24T10:05:00+00:00",
            mode="score_cdf",
            rows=40,
            skipped_rows=0,
            rows_per_sec=2200.0,
            peak_vram_mb=135.75,
            energy_joules=4.0,
        ),
    ]
    (dv_dir / "runs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )

    spark = create_local_delta_spark(app_name="test-deltavram-medallion", threads=2)
    try:
        counts_1 = run_medallion_pipeline(
            spark=spark,
            mode="local",
            bronze_root=bronze_root,
            lakehouse_root=lakehouse_root,
        )
        # Re-run to verify idempotent MERGE
        counts_2 = run_medallion_pipeline(
            spark=spark,
            mode="local",
            bronze_root=bronze_root,
            lakehouse_root=lakehouse_root,
        )
        assert counts_1 == counts_2
        assert counts_2["silver_deltavram_stream_runs"] == 3
        assert counts_2["gold_deltavram_run_summary"] == 2  # grouped by mode: train, score_cdf

        silver = (
            spark.read.format("delta")
            .load(str(lakehouse_root / "silver" / "deltavram_stream_runs"))
            .collect()
        )
        by_id = {row["run_id"]: row for row in silver}
        assert by_id["run_score_1"]["rows"] == 18
        assert by_id["run_score_1"]["quarantine_rate_pct"] == pytest.approx(10.0, abs=1e-4)

        gold = (
            spark.read.format("delta")
            .load(str(lakehouse_root / "gold" / "deltavram_run_summary"))
            .collect()
        )
        by_mode = {row["mode"]: row for row in gold}
        assert by_mode["score_cdf"]["run_count"] == 2
        assert by_mode["score_cdf"]["total_rows"] == 58
        assert by_mode["score_cdf"]["total_skipped_rows"] == 2
        assert by_mode["score_cdf"]["max_peak_vram_mb"] == pytest.approx(135.75, abs=1e-3)
        assert by_mode["score_cdf"]["total_energy_joules"] == pytest.approx(6.0, abs=1e-4)
    finally:
        spark.stop()
