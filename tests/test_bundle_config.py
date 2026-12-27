from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from subbit_databricks.medallion_etl import ALL_STREAMS, parse_streams_arg

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "databricks.yml"


def test_databricks_bundle_schema_and_job_contracts() -> None:
    cfg = yaml.safe_load(BUNDLE_PATH.read_text(encoding="utf-8"))

    assert cfg["bundle"]["name"] == "subbit-databricks"
    assert {"dev", "prod"}.issubset(cfg["targets"].keys())

    variables = cfg["variables"]
    for required_var in (
        "catalog",
        "schema",
        "volume_root",
        "pipeline_config_path",
        "etl_spark_version",
        "etl_node_type_id",
        "gpu_spark_version",
        "gpu_node_type_id",
    ):
        assert required_var in variables

    jobs = cfg["resources"]["jobs"]
    assert "subbit_medallion_job" in jobs
    assert "deltavram_closed_loop_job" in jobs

    # Standalone Medallion ETL runs on CPU compute and uses separated checkpoints
    medallion_task = jobs["subbit_medallion_job"]["tasks"][0]
    assert medallion_task["new_cluster"]["node_type_id"] == "${var.etl_node_type_id}"
    etl_params = medallion_task["python_wheel_task"]["parameters"]
    assert "--mode" in etl_params and "autoloader" in etl_params
    assert "${var.volume_root}/bronze" in etl_params
    assert "${var.volume_root}/_checkpoints" in etl_params

    # Closed-loop DAG: GPU scoring -> CPU telemetry ingestion
    closed_tasks = {t["task_key"]: t for t in jobs["deltavram_closed_loop_job"]["tasks"]}
    assert set(closed_tasks.keys()) == {"deltavram_score", "ingest_deltavram_telemetry"}
    assert closed_tasks["deltavram_score"]["new_cluster"]["node_type_id"] == "${var.gpu_node_type_id}"
    assert closed_tasks["deltavram_score"]["python_wheel_task"]["entry_point"] == "deltavram"

    ingest = closed_tasks["ingest_deltavram_telemetry"]
    assert ingest["depends_on"] == [{"task_key": "deltavram_score"}]
    assert ingest["new_cluster"]["node_type_id"] == "${var.etl_node_type_id}"
    ingest_params = ingest["python_wheel_task"]["parameters"]
    assert "--streams" in ingest_params and "deltavram_stream_runs" in ingest_params


def test_parse_streams_arg_validation() -> None:
    assert parse_streams_arg(None) == ALL_STREAMS
    assert parse_streams_arg("all") == ALL_STREAMS
    assert parse_streams_arg("deltavram_stream_runs") == ("deltavram_stream_runs",)
    assert parse_streams_arg("hf_ptq_runs, deltavram_stream_runs") == (
        "hf_ptq_runs",
        "deltavram_stream_runs",
    )
    with pytest.raises(ValueError, match="Unknown stream"):
        parse_streams_arg("deltavram_stream_runs,invalid_stream")


def test_free_serverless_bundle_contract() -> None:
    free_path = BUNDLE_PATH.parent / "bundles" / "free" / "databricks.yml"
    cfg = yaml.safe_load(free_path.read_text(encoding="utf-8"))
    assert cfg["bundle"]["name"] == "subbit-databricks-free"
    assert "free" in cfg["targets"]
    job = cfg["resources"]["jobs"]["subbit_medallion_serverless_job"]
    assert job["environments"][0]["spec"]["environment_version"] == "4"
    task = job["tasks"][0]
    assert "new_cluster" not in task
    assert task["environment_key"] == "serverless_env"
    assert task["python_wheel_task"]["entry_point"] == "subbit-dbx-etl"
