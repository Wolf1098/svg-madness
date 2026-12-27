"""Extensible pure-SVG geometric OCR & vector recognition plugin registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..parser import SVGDocument, SVGShapeNode  # noqa: F401 (re-exported for recognizer plugins)


@dataclass(slots=True)
class RecognizerEntry:
    """Metadata and callable for a registered vector recognizer."""

    name: str
    description: str
    fn: Callable[..., list[dict[str, Any]]]


_REGISTRY: dict[str, RecognizerEntry] = {}


def register_recognizer(
    name: str,
    description: str,
    fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> Callable[..., Any]:
    """Register a pure-SVG recognizer under `name`. Can be used as a decorator or function."""

    def _decorator(func: Callable[..., list[dict[str, Any]]]) -> Callable[..., list[dict[str, Any]]]:
        _REGISTRY[name] = RecognizerEntry(name=name, description=description, fn=func)
        return func

    if fn is not None:
        return _decorator(fn)
    return _decorator


def list_recognizers() -> list[dict[str, str]]:
    """Return compact metadata for all registered recognizers."""
    return [{"name": e.name, "description": e.description} for e in _REGISTRY.values()]


def filter_shapes(doc: SVGDocument, target_ids: list[str] | None = None) -> list[SVGShapeNode]:
    """Return shapes matching `target_ids` (by node_id or element_id), or all shapes if None."""
    if not target_ids:
        return list(doc.shapes)
    wanted = set(target_ids)
    return [s for s in doc.shapes if s.node_id in wanted or (s.element_id and s.element_id in wanted)]


def run_recognizers(
    doc: SVGDocument,
    modes: list[str] | None = None,
    *,
    target_ids: list[str] | None = None,
    limit: int = 50,
    offset: int = 0,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run selected (or all) registered recognizers on `doc` with pagination."""
    active_modes = list(modes) if modes else list(_REGISTRY.keys())
    unknown = [m for m in active_modes if m not in _REGISTRY]
    if unknown:
        raise ValueError(f"Unknown recognizer mode(s): {unknown}. Available: {list(_REGISTRY.keys())}")

    opts = options or {}
    all_detections: list[dict[str, Any]] = []
    counts_by_mode: dict[str, int] = {}

    for mode in active_modes:
        entry = _REGISTRY[mode]
        hits = entry.fn(doc, target_ids=target_ids, **opts)
        for h in hits:
            h.setdefault("mode", mode)
        counts_by_mode[mode] = len(hits)
        all_detections.extend(hits)

    total = len(all_detections)
    lim = max(1, min(int(limit), 500))
    off = max(0, int(offset))
    page = all_detections[off : off + lim]

    return {
        "available_modes": list(_REGISTRY.keys()),
        "modes_run": active_modes,
        "total_detections": total,
        "counts_by_mode": counts_by_mode,
        "offset": off,
        "limit": lim,
        "detections": page,
    }


# Import built-in recognizers to populate _REGISTRY on package import.
from . import barcodes, connectors, fractals, glyphs, polytopes, shading, symbols  # noqa: E402, F401

__all__ = [
    "RecognizerEntry",
    "filter_shapes",
    "list_recognizers",
    "register_recognizer",
    "run_recognizers",
]
