"""Deterministic unit conversions for medical device dimensions.

Conversions are table/formula based, never LLM-generated, so they are
reproducible and testable.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

# Nominal outer diameter (mm) per ISO 9626 for common hypodermic needle /
# catheter gauges (Stubs/Birmingham-derived). Used for gauge <-> mm
# conversions; gauges outside this table are not supported.
_GAUGE_TO_MM: dict[int, float] = {
    10: 3.40,
    12: 2.77,
    14: 2.11,
    15: 1.83,
    16: 1.65,
    17: 1.47,
    18: 1.27,
    19: 1.07,
    20: 0.91,
    21: 0.81,
    22: 0.72,
    23: 0.64,
    24: 0.56,
    25: 0.51,
    26: 0.46,
    27: 0.41,
    28: 0.36,
    29: 0.33,
    30: 0.30,
    31: 0.26,
    32: 0.23,
    33: 0.20,
    34: 0.18,
}

# 1 French unit = 1/3 mm of outer diameter.
_MM_PER_FRENCH = 1.0 / 3.0
_MM_PER_INCH = 25.4

_ALIASES = {
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "in": "in",
    "inch": "in",
    "inches": "in",
    "fr": "fr",
    "french": "fr",
    "g": "g",
    "ga": "g",
    "gauge": "g",
}


def _normalize_unit(unit: str) -> str | None:
    return _ALIASES.get(unit.strip().lower().rstrip("."))


def _gauge_to_mm(gauge: float) -> float | None:
    """Look up (or linearly interpolate) the OD in mm for a needle/catheter gauge."""
    gauges = sorted(_GAUGE_TO_MM)
    if gauge.is_integer() and int(gauge) in _GAUGE_TO_MM:
        return _GAUGE_TO_MM[int(gauge)]
    if gauge < gauges[0] or gauge > gauges[-1]:
        return None
    lower = max(g for g in gauges if g < gauge)
    upper = min(g for g in gauges if g > gauge)
    lower_mm, upper_mm = _GAUGE_TO_MM[lower], _GAUGE_TO_MM[upper]
    fraction = (gauge - lower) / (upper - lower)
    return lower_mm + fraction * (upper_mm - lower_mm)


def _mm_to_gauge(mm: float) -> float | None:
    """Inverse of ``_gauge_to_mm`` via linear interpolation over the table."""
    gauges = sorted(_GAUGE_TO_MM)
    mm_values = [_GAUGE_TO_MM[g] for g in gauges]  # descending as gauge increases
    if mm > mm_values[0] or mm < mm_values[-1]:
        return None
    for (g_lower, mm_lower), (g_upper, mm_upper) in zip(
        zip(gauges, mm_values), zip(gauges[1:], mm_values[1:])
    ):
        if mm_upper <= mm <= mm_lower:
            if mm_lower == mm_upper:
                return float(g_lower)
            fraction = (mm_lower - mm) / (mm_lower - mm_upper)
            return g_lower + fraction * (g_upper - g_lower)
    return None


def _to_mm(value: float, unit: str) -> float:
    if unit == "mm":
        return value
    if unit == "in":
        return value * _MM_PER_INCH
    if unit == "fr":
        return value * _MM_PER_FRENCH
    if unit == "g":
        mm = _gauge_to_mm(value)
        if mm is None:
            raise ValueError(f"Gauge {value} is outside the supported range (10G-34G).")
        return mm
    raise ValueError(f"Unsupported unit: {unit!r}")


def _from_mm(mm: float, unit: str) -> float:
    if unit == "mm":
        return mm
    if unit == "in":
        return mm / _MM_PER_INCH
    if unit == "fr":
        return mm / _MM_PER_FRENCH
    if unit == "g":
        gauge = _mm_to_gauge(mm)
        if gauge is None:
            raise ValueError(f"{mm:.3f} mm is outside the supported gauge range (10G-34G).")
        return gauge
    raise ValueError(f"Unsupported unit: {unit!r}")


@tool
def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert a medical device dimension between units.

    Supports catheter/needle gauge (G) <-> mm outer diameter (ISO 9626 nominal
    values, 10G-34G), French (Fr) <-> mm (1 Fr = 1/3 mm), and inch <-> mm.
    Conversions are table/formula based, not LLM-generated.

    Returns {value, unit, note} on success, or {error} if the units are
    unsupported or the value is outside the supported range.
    """
    from_norm = _normalize_unit(from_unit)
    to_norm = _normalize_unit(to_unit)
    if from_norm is None:
        return {"error": f"Unsupported source unit: {from_unit!r}"}
    if to_norm is None:
        return {"error": f"Unsupported target unit: {to_unit!r}"}

    try:
        mm = _to_mm(value, from_norm)
        converted = _from_mm(mm, to_norm)
    except ValueError as exc:
        return {"error": str(exc)}

    note = "Gauge conversions use ISO 9626 nominal outer-diameter values (10G-34G)."
    return {"value": converted, "unit": to_norm, "note": note}
