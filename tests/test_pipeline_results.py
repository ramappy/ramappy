"""Tests that history_middleware populates results (generated_resources, etc.) after step execution."""

from __future__ import annotations

import numpy as np

from ramappy.core.pipeline import ProcessingStepConfig
from ramappy.core.spectral_map import SpectralMap
from ramappy.pipeline.context import StepContext, StepRunner
from ramappy.pipeline.pipeline import Pipeline


def _make_map(n_rows=4, n_cols=4, n_bands=10) -> SpectralMap:
    x = np.linspace(500.0, 1500.0, n_bands)
    data = np.random.default_rng(42).random((n_rows * n_cols, n_bands)).astype(np.float32)
    return SpectralMap(x=x, data=data, img_width=n_cols, img_height=n_rows)


# ---------------------------------------------------------------------------
# helper: run a single named step and return the last history entry
# ---------------------------------------------------------------------------
def _run_step(hsi: SpectralMap, step_name: str, params: dict) -> ProcessingStepConfig:
    step_cfg = ProcessingStepConfig(step_id="test_step", name=step_name, params=params)
    runner = StepRunner()
    ctx = StepContext(data=hsi, step_config=step_cfg)
    runner.run(ctx)
    last = hsi.history.steps[-1]
    assert isinstance(last, ProcessingStepConfig)
    return last


# ---------------------------------------------------------------------------
# spectral_projection_image → generates an image
# ---------------------------------------------------------------------------
def test_spectral_projection_image_results_populated():
    hsi = _make_map()
    last = _run_step(hsi, "spectral_projection_image", {"res_id": "my_proj"})

    assert last.results is not None, "results must not be None after execution"
    assert last.results, "results must not be empty after execution"

    # id / res_id should echo the param
    assert last.results.get("id") == "my_proj" or last.results.get("image_id") is not None, (
        "results should contain id/image_id"
    )
    # generated_resources must list at least one image entry
    gen_resources = last.results.get("generated_resources", [])
    assert gen_resources, "generated_resources must not be empty"
    assert any(r["type"] == "image" for r in gen_resources), (
        f"expected at least one image in generated_resources, got {gen_resources}"
    )


# ---------------------------------------------------------------------------
# cluster → generates masks + spectra
# ---------------------------------------------------------------------------
def test_cluster_results_populated():
    hsi = _make_map()
    last = _run_step(hsi, "cluster", {"n_clusters": 2, "res_id": "km_group", "method": "kmeans"})

    assert last.results is not None, "results must not be None"
    assert last.results, "results must not be empty"

    gen_resources = last.results.get("generated_resources", [])
    types = {r["type"] for r in gen_resources}
    # cluster creates masks (and possibly spectra)
    assert "mask" in types, f"expected mask in generated_resources, got {types}"

    # generated_masks must be non-empty
    gen_masks = last.results.get("generated_masks", [])
    assert gen_masks, "generated_masks must not be empty"
    for entry in gen_masks:
        assert "id" in entry
        assert "name" in entry


# ---------------------------------------------------------------------------
# PCA → generates images
# ---------------------------------------------------------------------------
def test_pca_results_populated():
    hsi = _make_map(n_bands=20)
    last = _run_step(hsi, "pca", {"pca_n_components": 2})

    assert last.results is not None, "results must not be None"
    assert last.results, "results must not be empty"

    gen_resources = last.results.get("generated_resources", [])
    types = {r["type"] for r in gen_resources}
    assert "image" in types, f"expected image in generated_resources, got {types}"

    gen_images = last.results.get("generated_images", [])
    assert len(gen_images) == 2, f"expected 2 PCA images, got {len(gen_images)}"
    for entry in gen_images:
        assert "id" in entry
        assert "name" in entry


# ---------------------------------------------------------------------------
# Pipeline.run via higher-level API: results must round-trip through gen_pipeline
# ---------------------------------------------------------------------------
def test_pipeline_run_results_in_gen_pipeline_output():
    hsi = _make_map()
    step = ProcessingStepConfig(
        step_id="proj_1",
        name="spectral_projection_image",
        params={"res_id": "proj_img"},
    )

    pipeline = Pipeline(steps=[step])
    out = pipeline.run(hsi)

    assert out.history is not None
    assert len(out.history.steps) >= 1

    last = out.history.steps[-1]
    assert isinstance(last, ProcessingStepConfig)
    assert last.results, "results must be populated after pipeline.run()"

    # Serialising to dict should include results
    pipeline_dict = out.history.gen_pipeline("dict")
    step_dicts = pipeline_dict.get("pipeline", [])
    assert step_dicts, "gen_pipeline should contain pipeline steps"
    last_step_dict = step_dicts[-1]
    assert last_step_dict.get("results"), "serialised pipeline step must include non-empty results"
    gen = last_step_dict["results"].get("generated_resources", [])
    assert any(r["type"] == "image" for r in gen), (
        f"serialised results should have image in generated_resources, got {gen}"
    )
