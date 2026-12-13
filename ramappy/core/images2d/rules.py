from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from matplotlib import colormaps
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator
from pydantic_extra_types.color import Color

ColorType = Annotated[Color, PlainSerializer(lambda x: x.as_hex(format="long"), return_type=str)]
COLORMAPS_NAMES = StrEnum("COLORMAPS_NAMES", {cmap: cmap for cmap in colormaps})


class DataRules(BaseModel):
    """How an image is computed from the spectra."""

    mask: str | None = None
    """Only use the pixels of this mask."""

    roi_x_A: tuple[float, float] | None = None
    """Spectral range (min, max) of the signal."""

    roi_x_B: tuple[float, float] | None = None
    """Second spectral range (min, max), e.g. a reference band. The image is the ratio of range A to range B."""

    agg: Literal["mean", "area", "max", "min", "fwhm"] = "mean"
    """How the values in each spectral range are reduced to one number per pixel."""

    remove_baseline: bool | None = None
    """Subtract a rubberband (convex hull) baseline from the spectra within each spectral range before aggregating."""

    model_config = ConfigDict(validate_assignment=True)

    def update(self, data: dict) -> DataRules:
        for k, v in data.items():
            setattr(self, k, v)
        return self


class VizRules(BaseModel):
    """How an image is displayed."""

    cmap: COLORMAPS_NAMES | ColorType = COLORMAPS_NAMES.turbo
    """Colormap name, or a single color: the image then fades from transparent (or from ``color2``) to that color."""

    color2: ColorType | None = None
    """Start color of a two-color gradient to ``cmap``. Only used when ``cmap`` is a single color, not a named colormap."""

    invert: bool = False
    """Reverse the colormap."""

    vmin: float | None = None
    """Lower display limit as a fraction (0-1) of the data range. The data minimum is used when empty."""

    vmax: float | None = None
    """Upper display limit as a fraction (0-1) of the data range. The data maximum is used when empty."""

    auto_levels: bool | None = None
    """Set the display limits to the 5th and 95th percentiles of the data, overriding ``vmin`` and ``vmax``."""

    min: float | None = None
    """Lower display limit as an absolute data value. Takes precedence over ``vmin`` and ``auto_levels``."""

    max: float | None = None
    """Upper display limit as an absolute data value. Takes precedence over ``vmax`` and ``auto_levels``."""

    alpha: float | None = Field(ge=0, le=1, default=None)
    """Opacity, from 0 (transparent) to 1 (opaque)."""

    model_config = ConfigDict(validate_assignment=True)

    @field_validator("color2", mode="before")
    @classmethod
    def validate_color2(cls, v):
        if v == "k":
            return Color("black")
        return v

    def update(self, data: dict) -> VizRules:
        """Update VizRules with new data."""
        for k, v in data.items():
            setattr(self, k, v)
        return self
