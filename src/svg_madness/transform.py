"""2D points, bounding boxes, affine matrices, and SVG coordinate transforms."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

EPS = 1e-9

_TRANSFORM_CALL_RE = re.compile(
    r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_numbers(text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUMBER_RE.finditer(text)]


@dataclass(frozen=True, slots=True)
class Point:
    """Immutable 2D Euclidean point / vector."""

    x: float
    y: float

    def __add__(self, other: Point) -> Point:
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Point) -> Point:
        return Point(self.x - other.x, self.y - other.y)

    def __neg__(self) -> Point:
        return Point(-self.x, -self.y)

    def __mul__(self, scalar: float) -> Point:
        return Point(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Point:
        return Point(self.x * scalar, self.y * scalar)

    def __truediv__(self, scalar: float) -> Point:
        return Point(self.x / scalar, self.y / scalar)

    def dot(self, other: Point) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Point) -> float:
        return self.x * other.y - self.y * other.x

    def norm_sq(self) -> float:
        return self.x * self.x + self.y * self.y

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> Point:
        n = self.norm()
        if n <= EPS:
            return Point(0.0, 0.0)
        return Point(self.x / n, self.y / n)

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def angle(self) -> float:
        """Angle in radians in [-pi, pi]."""
        return math.atan2(self.y, self.x)

    def lerp(self, other: Point, t: float) -> Point:
        return Point(self.x + (other.x - self.x) * t, self.y + (other.y - self.y) * t)

    def rotated(self, angle_rad: float, origin: Point | None = None) -> Point:
        ox, oy = (origin.x, origin.y) if origin is not None else (0.0, 0.0)
        dx, dy = self.x - ox, self.y - oy
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return Point(ox + dx * c - dy * s, oy + dx * s + dy * c)

    def almost_equal(self, other: Point, tol: float = 1e-6) -> bool:
        return self.distance_to(other) <= tol


@dataclass(frozen=True, slots=True)
class BBox:
    """Axis-aligned 2D bounding box."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @classmethod
    def from_points(cls, points: Iterable[Point]) -> BBox:
        pts = list(points)
        if not pts:
            raise ValueError("Cannot build BBox from empty point sequence")
        return cls(
            min_x=min(p.x for p in pts),
            min_y=min(p.y for p in pts),
            max_x=max(p.x for p in pts),
            max_y=max(p.y for p in pts),
        )

    @property
    def width(self) -> float:
        return max(0.0, self.max_x - self.min_x)

    @property
    def height(self) -> float:
        return max(0.0, self.max_y - self.min_y)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Point:
        return Point((self.min_x + self.max_x) * 0.5, (self.min_y + self.max_y) * 0.5)

    @property
    def corners(self) -> tuple[Point, Point, Point, Point]:
        return (
            Point(self.min_x, self.min_y),
            Point(self.max_x, self.min_y),
            Point(self.max_x, self.max_y),
            Point(self.min_x, self.max_y),
        )

    def contains_point(self, p: Point, tol: float = 1e-9) -> bool:
        return (
            self.min_x - tol <= p.x <= self.max_x + tol
            and self.min_y - tol <= p.y <= self.max_y + tol
        )

    def contains_bbox(self, other: BBox, tol: float = 1e-6) -> bool:
        return (
            other.min_x >= self.min_x - tol
            and other.max_x <= self.max_x + tol
            and other.min_y >= self.min_y - tol
            and other.max_y <= self.max_y + tol
        )

    def overlaps(self, other: BBox, tol: float = 1e-9) -> bool:
        return (
            self.min_x <= other.max_x + tol
            and self.max_x >= other.min_x - tol
            and self.min_y <= other.max_y + tol
            and self.max_y >= other.min_y - tol
        )

    def intersection(self, other: BBox) -> BBox | None:
        ix0 = max(self.min_x, other.min_x)
        iy0 = max(self.min_y, other.min_y)
        ix1 = min(self.max_x, other.max_x)
        iy1 = min(self.max_y, other.max_y)
        if ix1 < ix0 or iy1 < iy0:
            return None
        return BBox(ix0, iy0, ix1, iy1)

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.min_x, other.min_x),
            min(self.min_y, other.min_y),
            max(self.max_x, other.max_x),
            max(self.max_y, other.max_y),
        )

    def expand(self, margin: float) -> BBox:
        return BBox(
            self.min_x - margin,
            self.min_y - margin,
            self.max_x + margin,
            self.max_y + margin,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "min_x": self.min_x,
            "min_y": self.min_y,
            "max_x": self.max_x,
            "max_y": self.max_y,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class Matrix2D:
    """2D affine transformation matrix following SVG matrix(a, b, c, d, e, f).

    Maps (x, y) -> (a*x + c*y + e, b*x + d*y + f).
    """

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    @classmethod
    def identity(cls) -> Matrix2D:
        return cls()

    @classmethod
    def translate(cls, tx: float, ty: float = 0.0) -> Matrix2D:
        return cls(1.0, 0.0, 0.0, 1.0, tx, ty)

    @classmethod
    def scale(cls, sx: float, sy: float | None = None) -> Matrix2D:
        return cls(sx, 0.0, 0.0, sx if sy is None else sy, 0.0, 0.0)

    @classmethod
    def rotate(cls, angle_deg: float, cx: float = 0.0, cy: float = 0.0) -> Matrix2D:
        rad = math.radians(angle_deg)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        rot = cls(cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
        if cx != 0.0 or cy != 0.0:
            return cls.translate(cx, cy) @ rot @ cls.translate(-cx, -cy)
        return rot

    @classmethod
    def skew_x(cls, angle_deg: float) -> Matrix2D:
        return cls(1.0, 0.0, math.tan(math.radians(angle_deg)), 1.0, 0.0, 0.0)

    @classmethod
    def skew_y(cls, angle_deg: float) -> Matrix2D:
        return cls(1.0, math.tan(math.radians(angle_deg)), 0.0, 1.0, 0.0, 0.0)

    def __matmul__(self, other: Matrix2D) -> Matrix2D:
        """Compose self after other: (self @ other).apply(p) == self.apply(other.apply(p))."""
        return Matrix2D(
            a=self.a * other.a + self.c * other.b,
            b=self.b * other.a + self.d * other.b,
            c=self.a * other.c + self.c * other.d,
            d=self.b * other.c + self.d * other.d,
            e=self.a * other.e + self.c * other.f + self.e,
            f=self.b * other.e + self.d * other.f + self.f,
        )

    def apply(self, pt: Point) -> Point:
        return Point(
            self.a * pt.x + self.c * pt.y + self.e,
            self.b * pt.x + self.d * pt.y + self.f,
        )

    def apply_vector(self, vx: float, vy: float) -> tuple[float, float]:
        return (self.a * vx + self.c * vy, self.b * vx + self.d * vy)

    def determinant(self) -> float:
        return self.a * self.d - self.b * self.c

    def is_invertible(self, tol: float = 1e-12) -> bool:
        return abs(self.determinant()) > tol

    def inverse(self) -> Matrix2D:
        det = self.determinant()
        if abs(det) <= 1e-12:
            raise ValueError("Singular matrix cannot be inverted")
        inv_det = 1.0 / det
        a = self.d * inv_det
        b = -self.b * inv_det
        c = -self.c * inv_det
        d = self.a * inv_det
        e = -(a * self.e + c * self.f)
        f = -(b * self.e + d * self.f)
        return Matrix2D(a, b, c, d, e, f)

    def is_identity(self, tol: float = 1e-9) -> bool:
        return (
            abs(self.a - 1.0) <= tol
            and abs(self.b) <= tol
            and abs(self.c) <= tol
            and abs(self.d - 1.0) <= tol
            and abs(self.e) <= tol
            and abs(self.f) <= tol
        )

    def is_similarity(self, tol: float = 1e-6) -> bool:
        """True if uniform scale + rotation/reflection + translation (preserves circles/angles)."""
        col1_sq = self.a * self.a + self.b * self.b
        col2_sq = self.c * self.c + self.d * self.d
        dot = self.a * self.c + self.b * self.d
        scale_ref = max(col1_sq, col2_sq, 1.0)
        return abs(col1_sq - col2_sq) <= tol * scale_ref and abs(dot) <= tol * scale_ref

    def is_rigid(self, tol: float = 1e-6) -> bool:
        """True if isometric (unit scale, orthogonal columns)."""
        col1_sq = self.a * self.a + self.b * self.b
        col2_sq = self.c * self.c + self.d * self.d
        dot = self.a * self.c + self.b * self.d
        return abs(col1_sq - 1.0) <= tol and abs(col2_sq - 1.0) <= tol and abs(dot) <= tol

    def decompose(self) -> dict[str, float]:
        """Decompose linear part into translation, rotation_deg, scale_x, scale_y, skew_x_deg."""
        sx = math.hypot(self.a, self.b)
        if sx > EPS:
            ax, bx = self.a / sx, self.b / sx
        else:
            ax, bx = 1.0, 0.0
        shear = ax * self.c + bx * self.d
        cx = self.c - ax * shear
        cy = self.d - bx * shear
        sy = math.hypot(cx, cy)
        if sy > EPS:
            shear /= sy
        else:
            sy = 0.0
        if self.determinant() < 0:
            sx = -sx
            ax, bx = -ax, -bx
        rotation_deg = math.degrees(math.atan2(bx, ax))
        skew_x_deg = math.degrees(math.atan(shear))
        return {
            "tx": self.e,
            "ty": self.f,
            "scale_x": sx,
            "scale_y": sy,
            "rotation_deg": rotation_deg,
            "skew_x_deg": skew_x_deg,
        }

    def almost_equal(self, other: Matrix2D, tol: float = 1e-6) -> bool:
        return (
            abs(self.a - other.a) <= tol
            and abs(self.b - other.b) <= tol
            and abs(self.c - other.c) <= tol
            and abs(self.d - other.d) <= tol
            and abs(self.e - other.e) <= tol
            and abs(self.f - other.f) <= tol
        )

    def to_svg(self, precision: int = 6) -> str:
        if self.is_identity():
            return ""

        def fmt(v: float) -> str:
            if abs(v) < 10 ** (-precision):
                v = 0.0
            s = f"{v:.{precision}f}".rstrip("0").rstrip(".")
            return s if s != "-0" else "0"

        if (
            abs(self.a - 1.0) <= 1e-9
            and abs(self.b) <= 1e-9
            and abs(self.c) <= 1e-9
            and abs(self.d - 1.0) <= 1e-9
        ):
            return f"translate({fmt(self.e)}, {fmt(self.f)})"
        return (
            f"matrix({fmt(self.a)} {fmt(self.b)} {fmt(self.c)} "
            f"{fmt(self.d)} {fmt(self.e)} {fmt(self.f)})"
        )


def parse_transform(expr: str | None) -> Matrix2D:
    """Parse an SVG transform attribute string into a composite Matrix2D."""
    if not expr or not expr.strip():
        return Matrix2D.identity()

    pos = 0
    total = Matrix2D.identity()
    text = expr.strip()

    for match in _TRANSFORM_CALL_RE.finditer(text):
        between = text[pos : match.start()].strip().strip(",")
        if between:
            raise ValueError(f"Unexpected token in transform attribute: {between!r}")
        pos = match.end()

        fn = match.group(1).lower()
        args = _parse_numbers(match.group(2))

        if fn == "matrix":
            if len(args) != 6:
                raise ValueError(f"matrix() expects 6 arguments, got {len(args)}")
            m = Matrix2D(*args)
        elif fn == "translate":
            if len(args) == 1:
                m = Matrix2D.translate(args[0], 0.0)
            elif len(args) == 2:
                m = Matrix2D.translate(args[0], args[1])
            else:
                raise ValueError(f"translate() expects 1 or 2 arguments, got {len(args)}")
        elif fn == "scale":
            if len(args) == 1:
                m = Matrix2D.scale(args[0])
            elif len(args) == 2:
                m = Matrix2D.scale(args[0], args[1])
            else:
                raise ValueError(f"scale() expects 1 or 2 arguments, got {len(args)}")
        elif fn == "rotate":
            if len(args) == 1:
                m = Matrix2D.rotate(args[0])
            elif len(args) == 3:
                m = Matrix2D.rotate(args[0], args[1], args[2])
            else:
                raise ValueError(f"rotate() expects 1 or 3 arguments, got {len(args)}")
        elif fn == "skewx":
            if len(args) != 1:
                raise ValueError(f"skewX() expects 1 argument, got {len(args)}")
            m = Matrix2D.skew_x(args[0])
        elif fn == "skewy":
            if len(args) != 1:
                raise ValueError(f"skewY() expects 1 argument, got {len(args)}")
            m = Matrix2D.skew_y(args[0])
        else:  # pragma: no cover
            raise ValueError(f"Unsupported transform function: {fn}")

        total = total @ m

    trailing = text[pos:].strip().strip(",")
    if trailing:
        raise ValueError(f"Unexpected trailing token in transform attribute: {trailing!r}")
    return total


def parse_viewbox(viewbox_str: str | None) -> tuple[float, float, float, float] | None:
    """Parse an SVG viewBox string into (min_x, min_y, width, height)."""
    if not viewbox_str or not viewbox_str.strip():
        return None
    nums = _parse_numbers(viewbox_str)
    if len(nums) != 4:
        raise ValueError(f"viewBox must have 4 numbers, got {len(nums)}: {viewbox_str!r}")
    return (nums[0], nums[1], nums[2], nums[3])


def viewbox_transform(
    viewbox: tuple[float, float, float, float],
    viewport_width: float,
    viewport_height: float,
    preserve_aspect_ratio: str = "xMidYMid meet",
    viewport_x: float = 0.0,
    viewport_y: float = 0.0,
) -> Matrix2D:
    """Compute the SVG viewBox-to-viewport coordinate transformation matrix."""
    vb_x, vb_y, vb_w, vb_h = viewbox
    if vb_w <= 0 or vb_h <= 0 or viewport_width <= 0 or viewport_height <= 0:
        return Matrix2D.identity()

    parts = preserve_aspect_ratio.strip().split()
    align = "xMidYMid"
    meet_or_slice = "meet"
    for p in parts:
        if p in ("meet", "slice"):
            meet_or_slice = p
        elif p != "defer":
            align = p

    sx = viewport_width / vb_w
    sy = viewport_height / vb_h

    if align == "none":
        tx = viewport_x - vb_x * sx
        ty = viewport_y - vb_y * sy
        return Matrix2D(sx, 0.0, 0.0, sy, tx, ty)

    scale = min(sx, sy) if meet_or_slice == "meet" else max(sx, sy)
    tx = viewport_x - vb_x * scale
    ty = viewport_y - vb_y * scale

    extra_x = viewport_width - vb_w * scale
    extra_y = viewport_height - vb_h * scale

    if align.startswith("xMid"):
        tx += extra_x * 0.5
    elif align.startswith("xMax"):
        tx += extra_x

    if align.endswith("YMid"):
        ty += extra_y * 0.5
    elif align.endswith("YMax"):
        ty += extra_y

    return Matrix2D(scale, 0.0, 0.0, scale, tx, ty)
