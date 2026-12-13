"""Declared step outputs (``generates_resources``) must match what the steps actually create."""

from __future__ import annotations

import numpy as np
import pytest

from ramappy.core.pipeline import PipelineGeneratedResourceSpec, PipelineStepRegistry
from ramappy.core.spectral_map import SpectralMap

COLLECTIONS = {"image": "images", "mask": "masks", "spectrum": "spectra"}


def _make_map() -> SpectralMap:
    rng = np.random.default_rng(0)
    x = np.linspace(500.0, 1500.0, 40)
    return SpectralMap(x=x, data=rng.random((36, 40)), img_width=6, img_height=6)


@pytest.mark.parametrize(
    ("step_name", "params"),
    [
        ("pca", {"pca_n_components": 3, "id": "pc", "compute_residuals": True}),
        ("pca", {"pca_n_components": 2, "id": "pc"}),
        ("cluster", {"n_clusters": 3, "id": "km", "method": "kmeans"}),
        ("nfindr", {"n_endmembers": 3, "id": "nf", "gen_endmember_masks": True}),
        ("spectral_projection_image", {"id": "proj"}),
        ("despike", {}),
    ],
)
def test_expected_ids_match_created_resources(step_name: str, params: dict) -> None:
    hsi = _make_map()
    step = PipelineStepRegistry.get_step(step_name)
    validated = step.validate_params(params)
    step.run(hsi, validated)
    field_params = validated.model_dump()

    for output in step.generates_resources:
        expected = output.expected_ids(field_params)
        assert expected is not None, f"{step_name}: ids of {output.default_name!r} should be predictable"
        created = set(getattr(hsi, COLLECTIONS[output.type]).keys())
        assert set(expected) <= created, f"{step_name}: {output.default_name!r} expected {expected}, got {created}"


def test_expected_ids_edge_cases() -> None:
    multiple = PipelineGeneratedResourceSpec(
        "image", "Images", multiple=True, id_pattern="{res_id}_{index}", count_param="n", condition_param="on"
    )
    assert multiple.expected_ids({"res_id": "g", "n": 2, "on": True}) == ["g_0", "g_1"]
    assert multiple.expected_ids({"res_id": "g", "n": 2, "on": False}) == []
    assert multiple.expected_ids({"res_id": "g", "n": 0.9, "on": True}) is None  # decided at run time
    assert multiple.expected_ids({"res_id": None, "n": 2, "on": True}) is None

    single = PipelineGeneratedResourceSpec("spectrum", "Spectrum")
    assert single.expected_ids({"res_id": "s"}) == ["s"]
    assert single.expected_ids({}) is None
    assert PipelineGeneratedResourceSpec("mask", "Fixed", id_pattern="spikes").expected_ids({}) == ["spikes"]
