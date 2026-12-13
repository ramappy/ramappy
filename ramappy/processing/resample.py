"""Spectral-axis resampling processing step."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator
from scipy.interpolate import make_interp_spline

from ramappy import const
from ramappy.core import SpectralMap, Spectrum
from ramappy.core.pipeline import (
    ParamsAcceptRoIX,
    PipelineResourceSpec,
    SingleModelParamsValidator,
    StepClass,
    StepParams,
    pipeline_step,
)
from ramappy.utils import common_roi_overlap, merge_arrays, select_x_indices, whittaker_smooth
from ramappy.utils.array import validate_spectral_axis


class StepResampleParams(StepParams, ParamsAcceptRoIX):
    """Parameters for `resample`.

    The pipeline step takes its target grid from ``spectrum_step`` or ``ref_spectrum_id``
    only; an explicit ``x_grid`` is available only when calling `resample` directly.
    """

    method: Literal["spline", "whittaker"] = "spline"
    """Resampling method (`"spline"` or `"whittaker"`)."""

    spline_kind: Literal["zero", "slinear", "quadratic", "cubic"] | None = "cubic"
    """Spline interpolation kind when ``method='spline'``."""

    spectrum_step: float | None = None
    """Step used to build an evenly spaced grid. Mutually exclusive with ``ref_spectrum_id``."""

    ref_spectrum_id: str | None = None
    """Identifier of the reference spectrum to use for resampling. If provided, the x-axis of this spectrum will be used as the target grid. Mutually exclusive with ``spectrum_step``."""

    roi_tol: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    """Maximum distance the target grid may extend beyond the data ROI, in spectral units. Defaults to one median spectral step."""

    @model_validator(mode="after")
    def _check_mutually_exclusive_grid(self) -> StepResampleParams:
        provided = sum(x is not None for x in (self.spectrum_step, self.ref_spectrum_id))
        if provided != 1:
            raise ValueError("Exactly one of 'spectrum_step' or 'ref_spectrum_id' must be provided.")
        return self


@pipeline_step(
    step_name="resample",
    params_validator=SingleModelParamsValidator(StepResampleParams),
    friendly_name="Resample",
    step_category=StepClass.PROCESSING,
    modifies_spectral_axis=True,
    required_resources=(PipelineResourceSpec("ref_spectrum_id", "spectrum"),),
)
def resample(
    spectral_map: SpectralMap | Spectrum,
    *,
    method: Literal["spline", "whittaker"] = "spline",
    spline_kind: Literal["zero", "slinear", "quadratic", "cubic"] | None = "cubic",
    spectrum_step: float | None = None,
    roi_x: npt.ArrayLike | None = None,
    x_grid: npt.ArrayLike | None = None,
    ref_spectrum_id: str | None = None,
    roi_tol: float | None = None,
):
    """Resample spectra onto a new spectral grid.

    Parameters
    ----------
    spectral_map
        Map or spectrum container to be resampled in place.
    method
        Resampling method (`"spline"` or `"whittaker"`).
    spline_kind
        Spline interpolation kind when ``method='spline'``.
    spectrum_step
        Step used to build an evenly spaced grid. Mutually exclusive with
        ``ref_spectrum_id`` and ``x_grid``.
    roi_x
        Region(s) of interest, as ``[start, end]`` or a list of such pairs. It
        selects the range covered by the new grid (see Notes for how it combines
        with each grid source). Defaults to the current ROI of the data.
    x_grid
        Explicit target grid. A flat sequence is a single region; a list of
        sequences gives one region each. Mutually exclusive with
        ``spectrum_step`` and ``ref_spectrum_id``.
    ref_spectrum_id
        Identifier of the reference spectrum to use for resampling. If provided,
        the x-axis of this spectrum will be used as the target grid. Mutually
        exclusive with ``spectrum_step`` and ``x_grid``.
    roi_tol
        Maximum distance the target grid may extend beyond the data ROI, in
        spectral units. Defaults to one median spectral step.

    Notes
    -----
    How ``roi_x`` combines with the grid source:

    - ``spectrum_step``: one evenly spaced grid is built per ROI region.
    - ``ref_spectrum_id``: the reference x-axis is cut to ``roi_x``, falling back
      to the reference spectrum's own ROI.
    - ``x_grid`` as a flat sequence: it carries no region information, so
      ``roi_x`` selects the regions to keep.
    - ``x_grid`` as a list of regions: each region defines its own ROI and
      ``roi_x`` is ignored.

    With ``method='spline'``, target points beyond the data range (by at most
    ``roi_tol``) take the nearest edge value instead of being extrapolated. A larger
    overshoot raises ``ValueError``, as does a grid that does not overlap the data ROI.

    With ``method='whittaker'`` extrapolation is rejected, and the smoothing
    order is reduced automatically on very short grids.

    Raises
    ------
    ValueError
        If method is unknown, parameters are invalid or conflicting (e.g.
        multiple target grid parameters provided), reference spectrum is not
        found, ROIs are incompatible, or interpolation fails.
    """
    if method not in {"spline", "whittaker"}:
        raise ValueError(f"Method {method} is not recognized.")

    if roi_tol is not None and (not np.isfinite(roi_tol) or roi_tol < 0):
        raise ValueError("roi_tol must be finite and nonnegative")
    if spectrum_step is not None and (not np.isfinite(spectrum_step) or spectrum_step <= 0):
        raise ValueError("spectrum_step must be finite and positive")

    provided = sum(x is not None for x in (spectrum_step, ref_spectrum_id, x_grid))
    if provided != 1:
        raise ValueError("Exactly one of 'spectrum_step', 'ref_spectrum_id', or 'x_grid' must be provided.")

    if spectrum_step is not None:
        check_roi = roi_x is not None
        roi_x_arr = np.atleast_2d(spectral_map.roi_x if roi_x is None else roi_x)
        x_grid_list = [np.arange(float(r[0]), float(r[1]) + spectrum_step / 2.0, spectrum_step) for r in roi_x_arr]
    elif ref_spectrum_id is not None:
        check_roi = True
        if isinstance(spectral_map, SpectralMap):
            try:
                ref_spec = spectral_map.spectra[ref_spectrum_id]
            except KeyError as e:
                raise ValueError(f"Reference spectrum '{ref_spectrum_id}' not found.") from e
        else:
            raise ValueError("ref_spectrum_id is provided but spectral_map is not a SpectralMap instance")

        target_roi = roi_x if roi_x is not None else getattr(ref_spec, "roi_x", None)
        roi_x_arr = np.array([[ref_spec.x[0], ref_spec.x[-1]]]) if target_roi is None else np.atleast_2d(target_roi)
        x_indices = select_x_indices(ref_spec.x, roi_x_arr, keep_regions=True)
        if not isinstance(x_indices, list):
            x_indices = [x_indices]
        x_grid_list = [np.asarray(ref_spec.x[idx], dtype=float) for idx in x_indices]
    else:  # x_grid is not None
        check_roi = True
        # Check if x_grid is a single 1D grid (either a 1D array, or a list of numbers)
        # We can check this by testing if the first element is a scalar (i.e. not iterable)
        x_grid_arr = np.asarray(x_grid, dtype=object)
        first_elem = x_grid_arr[0] if x_grid_arr.size > 0 else None
        is_flat_grid = first_elem is None or not hasattr(first_elem, "__iter__") or isinstance(first_elem, (str, bytes))
        x_grid_list = (
            [np.asarray(x_grid, dtype=float)] if is_flat_grid else [np.asarray(r, dtype=float) for r in x_grid_arr]
        )
        for grid in x_grid_list:
            validate_spectral_axis(grid)
        # A flat grid carries no region information, so roi_x selects the regions;
        # a grid given as a list of regions already defines its own ROIs and roi_x is ignored.
        if is_flat_grid and roi_x is not None:
            x_flat = x_grid_list[0]
            x_indices = select_x_indices(x_flat, np.atleast_2d(roi_x), keep_regions=True)
            if not isinstance(x_indices, list):
                x_indices = [x_indices]
            x_grid_list = [x_flat[idx] for idx in x_indices]
            if len(x_grid_list) == 0 or any(len(g) == 0 for g in x_grid_list):
                raise ValueError("No overlapping regions of interest")
        roi_x_arr = np.array([[ri[0], ri[-1]] for ri in x_grid_list])

    new_x = np.hstack(x_grid_list)
    validate_spectral_axis(new_x)

    if check_roi:
        roi_x_common = common_roi_overlap(roi_x_arr, spectral_map.roi_x)
        if len(roi_x_common) == 0:
            raise ValueError("No overlapping regions of interest")
        # Allow endpoints to overshoot the data boundary by up to `roi_tol` (default: one median step).
        # Small overruns are safe because the spline branch already clamps out-of-range
        # queries to edge values, so no unphysical extrapolation occurs.
        if roi_tol is not None:
            delta = roi_tol
        else:
            delta = np.median(np.diff(spectral_map.x)) if len(spectral_map.x) > 1 else 1.0
        if not len(roi_x_arr) == len(roi_x_common) or not np.allclose(
            roi_x_common.ravel(), roi_x_arr.ravel(), atol=delta, rtol=0.0
        ):
            raise ValueError("Regions of interest do not fully match")

    intensities = np.empty((spectral_map.data.shape[const.Axis.PIXEL], len(new_x)), dtype=spectral_map.data.dtype)

    offset = 0
    for i, x_region in enumerate(x_grid_list):
        roi_x_cur = roi_x_arr[i]
        source_region = next(
            (region for region in spectral_map.roi_x if region[0] <= roi_x_cur[1] and region[1] >= roi_x_cur[0]),
            None,
        )
        if source_region is None:
            raise ValueError("No overlapping regions of interest")
        allowed = select_x_indices(spectral_map.x, source_region)
        start = max(allowed.start, np.searchsorted(spectral_map.x, roi_x_cur[0], side="right") - 1)
        stop = min(allowed.stop, np.searchsorted(spectral_map.x, roi_x_cur[1], side="left") + 1)
        if method == "spline":
            # a spline of degree k needs k + 1 source samples around the target points
            required = {"zero": 1, "slinear": 2, "quadratic": 3, "cubic": 4}[spline_kind or "cubic"]
            stop = min(allowed.stop, max(stop, start + required))
            start = max(allowed.start, min(start, stop - required))
        x_idx = slice(int(start), int(stop))
        idxs = (slice(None), x_idx)
        x_cur = np.array(x_region, dtype=new_x.dtype)
        x_cur.sort()
        if method == "whittaker":
            x_source = spectral_map.x[x_idx]
            roundoff = np.finfo(float).eps * max(1.0, abs(float(x_source[0])), abs(float(x_source[-1]))) * 8
            if x_cur[0] < x_source[0] - roundoff or x_cur[-1] > x_source[-1] + roundoff:
                raise ValueError("Whittaker resampling does not extrapolate beyond measured data")
            x_cur = np.clip(x_cur, x_source[0], x_source[-1])
        try:
            if method == "whittaker":
                x_merge, (old_roi_idx, grid_idx) = merge_arrays(spectral_map.x[x_idx], x_cur)
                if len(x_merge) == 1:
                    intensities[:, offset : offset + 1] = spectral_map.data[idxs]
                    offset += len(x_cur)
                    continue

                w = np.zeros_like(x_merge, dtype=spectral_map.data.dtype)  # weights
                w[old_roi_idx] = 1.0  # set weight for observed values to 1

                intensities_new = np.zeros(
                    (spectral_map.data[idxs].shape[const.Axis.PIXEL], len(x_merge)),
                    dtype=spectral_map.data.dtype,
                )
                intensities_new[:, old_roi_idx] = spectral_map.data[idxs]

                whittaker_order = min(4, max(1, len(x_merge) - 1))
                intensities[:, offset : offset + len(x_cur)] = whittaker_smooth(
                    intensities_new, 0.1, order=whittaker_order, w=w, x=x_merge
                )[:, grid_idx]

            elif method == "spline":
                spline_kind = spline_kind or "cubic"
                src_data = spectral_map.data[idxs]
                # Use edge values for any out-of-range points (e.g., tiny floating-point
                # boundary overruns after ROI validation). Extrapolating with a
                # polynomial outside the measured range can produce large unphysical
                # values; clamping to the edge spectrum is always conservative.
                fill_below = src_data[:, 0]
                fill_above = src_data[:, -1]
                x_src = spectral_map.x[x_idx]
                if len(x_src) == 1:
                    intensities[:, offset : offset + len(x_cur)] = src_data[:, :1]
                elif spline_kind == "zero":
                    # Piecewise-constant: return the value of the left-hand neighbour.
                    # np.clip ensures out-of-range queries map to edge values.
                    idx = np.clip(
                        np.searchsorted(x_src, x_cur, side="right") - 1,
                        0,
                        len(x_src) - 1,
                    )
                    intensities[:, offset : offset + len(x_cur)] = src_data[:, idx]
                else:
                    k = {"slinear": 1, "quadratic": 2, "cubic": 3}[spline_kind]
                    spl = make_interp_spline(x_src, src_data, k=k, axis=int(const.Axis.SPECTRAL), check_finite=False)
                    result = spl(x_cur).astype(src_data.dtype, copy=False)
                    below = x_cur < x_src[0]
                    above = x_cur > x_src[-1]
                    if below.any():
                        result[:, below] = fill_below[:, np.newaxis]
                    if above.any():
                        result[:, above] = fill_above[:, np.newaxis]
                    intensities[:, offset : offset + len(x_cur)] = result
        except ValueError as e:
            raise ValueError("Could not resample spectrum over the provided range.") from e
        offset += len(x_cur)

    spectral_map.data = intensities
    spectral_map.x = new_x
    spectral_map.roi_x = roi_x_arr  # type: ignore[assignment]
