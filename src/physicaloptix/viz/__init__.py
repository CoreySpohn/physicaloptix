"""Stateless renderers for physicaloptix objects, built on eyepiece.

Lazy by design: every public name imports on first attribute access, so the
base install never needs the viz extra, and loading one function never loads
another's module. The eyepiece-consuming names raise an actionable
ImportError without the viz extra; the side-view ray tracers
(``physicaloptix.viz.raytrace``) need only NumPy and SciPy.
"""

from hwoutils.lazy import lazy_names

_LAZY = {
    "plot_field": "fields",
    "contrast_row": "fields",
    "draw_dark_zone": "fields",
    "field_columns": "columns",
    "plot_path": "train",
    "native_dpi": "train",
    "prepare_speckles": "_prepare",
    "animate_speckles": "boiling",
    "boiling_strip": "boiling",
    "plot_contrast_profile": "profiles",
    "plot_propagation": "propagation",
    "plot_near_to_far": "fresnel",
    "prepare_near_to_far": "fresnel",
    "plot_fresnel_zones": "fresnel",
    "plot_cornu": "fresnel",
    "ray_train": "rays",
    "mirror_train": "rays",
    "plot_mirror": "rays",
    "plot_zernike_pyramid": "modes",
    "plot_field_ellipse": "speckle",
    "plot_speckle_ensemble": "speckle",
}

# Names that do not go through eyepiece at all.
_LAZY_PLAIN = {
    "trace_paraxial": "raytrace",
    "beam_polygons": "raytrace",
    "strip_polygons": "raytrace",
    "trace_mirrors": "raytrace",
    "trace_surfaces": "raytrace",
    "unfold": "raytrace",
    "ray_crossing": "raytrace",
    "parabola": "raytrace",
    "hyperbola": "raytrace",
    "Mirror": "raytrace",
}

__all__ = sorted([*_LAZY, *_LAZY_PLAIN])

__getattr__, __dir__ = lazy_names(__name__, _LAZY, needs="eyepiece", plain=_LAZY_PLAIN)
