"""SVG path data parser, canonical segments, primitives, and serialization."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence, Union

from .transform import EPS, Matrix2D, Point

_CMD_CHARS = set("MmLlHhVvCcSsQqTtAaZz")
_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# Number of numeric/flag args per command; 'f' means boolean flag (0/1), 'n' means float.
_CMD_SIGNATURES: dict[str, str] = {
    "M": "nn",
    "L": "nn",
    "H": "n",
    "V": "n",
    "C": "nnnnnn",
    "S": "nnnn",
    "Q": "nnnn",
    "T": "nn",
    "A": "nnnffnn",
    "Z": "",
}


def _fmt_num(v: float, precision: int = 6) -> str:
    if abs(v) < 10 ** (-precision):
        v = 0.0
    s = f"{v:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _arc_endpoint_to_center(
    p0: Point,
    p1: Point,
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: bool,
    sweep: bool,
) -> tuple[Point, float, float, float, float, float] | None:
    """W3C SVG F.6.5/F.6.6 conversion from endpoint parameterization to center parameterization.

    Returns (center, rx, ry, phi_rad, theta1_rad, dtheta_rad) or None if degenerate (line).
    """
    if p0.almost_equal(p1, tol=1e-12) or rx == 0.0 or ry == 0.0:
        return None

    rx = abs(rx)
    ry = abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    dx2 = (p0.x - p1.x) * 0.5
    dy2 = (p0.y - p1.y) * 0.5

    x1p = cos_phi * dx2 + sin_phi * dy2
    y1p = -sin_phi * dx2 + cos_phi * dy2

    rx_sq = rx * rx
    ry_sq = ry * ry
    x1p_sq = x1p * x1p
    y1p_sq = y1p * y1p

    # Scale radii up if endpoints are too far apart
    lam = x1p_sq / rx_sq + y1p_sq / ry_sq
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale
        rx_sq = rx * rx
        ry_sq = ry * ry

    num = max(0.0, rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq)
    den = rx_sq * y1p_sq + ry_sq * x1p_sq
    factor = math.sqrt(num / den) if den > 1e-18 else 0.0
    if large_arc == sweep:
        factor = -factor

    cxp = factor * (rx * y1p / ry)
    cyp = factor * (-ry * x1p / rx)

    cx = cos_phi * cxp - sin_phi * cyp + (p0.x + p1.x) * 0.5
    cy = sin_phi * cxp + cos_phi * cyp + (p0.y + p1.y) * 0.5

    def vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        det = ux * vy - uy * vx
        return math.atan2(det, dot)

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry

    theta1 = vec_angle(1.0, 0.0, ux, uy)
    dtheta = vec_angle(ux, uy, vx, vy)

    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    return (Point(cx, cy), rx, ry, phi, theta1, dtheta)


@dataclass(frozen=True, slots=True)
class LineSegment:
    """Straight line segment from start to end."""

    start: Point
    end: Point
    is_close: bool = False

    def point_at(self, t: float) -> Point:
        return self.start.lerp(self.end, t)

    def derivative_at(self, t: float) -> Point:
        return self.end - self.start

    def second_derivative_at(self, t: float) -> Point:
        return Point(0.0, 0.0)

    def reversed(self) -> LineSegment:
        return LineSegment(self.end, self.start, is_close=self.is_close)

    def transform(self, m: Matrix2D) -> LineSegment:
        return LineSegment(m.apply(self.start), m.apply(self.end), is_close=self.is_close)

    def to_svg_cmd(self, precision: int = 6) -> str:
        if self.is_close:
            return "Z"
        return f"L {_fmt_num(self.end.x, precision)} {_fmt_num(self.end.y, precision)}"


@dataclass(frozen=True, slots=True)
class QuadraticBezier:
    """Quadratic Bezier segment P(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2."""

    start: Point
    control: Point
    end: Point

    def point_at(self, t: float) -> Point:
        mt = 1.0 - t
        return (
            self.start * (mt * mt)
            + self.control * (2.0 * mt * t)
            + self.end * (t * t)
        )

    def derivative_at(self, t: float) -> Point:
        mt = 1.0 - t
        return (self.control - self.start) * (2.0 * mt) + (self.end - self.control) * (2.0 * t)

    def second_derivative_at(self, t: float) -> Point:
        return (self.start - 2.0 * self.control + self.end) * 2.0

    def to_cubic(self) -> CubicBezier:
        c1 = self.start + (self.control - self.start) * (2.0 / 3.0)
        c2 = self.end + (self.control - self.end) * (2.0 / 3.0)
        return CubicBezier(self.start, c1, c2, self.end)

    def split(self, t: float) -> tuple[QuadraticBezier, QuadraticBezier]:
        q0 = self.start.lerp(self.control, t)
        q1 = self.control.lerp(self.end, t)
        mid = q0.lerp(q1, t)
        return (
            QuadraticBezier(self.start, q0, mid),
            QuadraticBezier(mid, q1, self.end),
        )

    def reversed(self) -> QuadraticBezier:
        return QuadraticBezier(self.end, self.control, self.start)

    def transform(self, m: Matrix2D) -> QuadraticBezier:
        return QuadraticBezier(
            m.apply(self.start), m.apply(self.control), m.apply(self.end)
        )

    def to_svg_cmd(self, precision: int = 6) -> str:
        return (
            f"Q {_fmt_num(self.control.x, precision)} {_fmt_num(self.control.y, precision)} "
            f"{_fmt_num(self.end.x, precision)} {_fmt_num(self.end.y, precision)}"
        )


@dataclass(frozen=True, slots=True)
class CubicBezier:
    """Cubic Bezier segment from start through control1, control2 to end."""

    start: Point
    control1: Point
    control2: Point
    end: Point

    def point_at(self, t: float) -> Point:
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        return (
            self.start * (mt2 * mt)
            + self.control1 * (3.0 * mt2 * t)
            + self.control2 * (3.0 * mt * t2)
            + self.end * (t2 * t)
        )

    def derivative_at(self, t: float) -> Point:
        mt = 1.0 - t
        return (
            (self.control1 - self.start) * (3.0 * mt * mt)
            + (self.control2 - self.control1) * (6.0 * mt * t)
            + (self.end - self.control2) * (3.0 * t * t)
        )

    def second_derivative_at(self, t: float) -> Point:
        mt = 1.0 - t
        return (
            (self.control2 - 2.0 * self.control1 + self.start) * (6.0 * mt)
            + (self.end - 2.0 * self.control2 + self.control1) * (6.0 * t)
        )

    def split(self, t: float) -> tuple[CubicBezier, CubicBezier]:
        p01 = self.start.lerp(self.control1, t)
        p12 = self.control1.lerp(self.control2, t)
        p23 = self.control2.lerp(self.end, t)
        p012 = p01.lerp(p12, t)
        p123 = p12.lerp(p23, t)
        mid = p012.lerp(p123, t)
        return (
            CubicBezier(self.start, p01, p012, mid),
            CubicBezier(mid, p123, p23, self.end),
        )

    def reversed(self) -> CubicBezier:
        return CubicBezier(self.end, self.control2, self.control1, self.start)

    def transform(self, m: Matrix2D) -> CubicBezier:
        return CubicBezier(
            m.apply(self.start),
            m.apply(self.control1),
            m.apply(self.control2),
            m.apply(self.end),
        )

    def to_svg_cmd(self, precision: int = 6) -> str:
        return (
            f"C {_fmt_num(self.control1.x, precision)} {_fmt_num(self.control1.y, precision)} "
            f"{_fmt_num(self.control2.x, precision)} {_fmt_num(self.control2.y, precision)} "
            f"{_fmt_num(self.end.x, precision)} {_fmt_num(self.end.y, precision)}"
        )


@dataclass(frozen=True, slots=True)
class ArcSegment:
    """SVG elliptical arc segment."""

    start: Point
    rx: float
    ry: float
    x_axis_rotation_deg: float
    large_arc: bool
    sweep: bool
    end: Point

    def center_parameterization(self) -> tuple[Point, float, float, float, float, float] | None:
        return _arc_endpoint_to_center(
            self.start,
            self.end,
            self.rx,
            self.ry,
            self.x_axis_rotation_deg,
            self.large_arc,
            self.sweep,
        )

    def point_at(self, t: float) -> Point:
        cp = self.center_parameterization()
        if cp is None:
            return self.start.lerp(self.end, t)
        center, rx, ry, phi, theta1, dtheta = cp
        theta = theta1 + t * dtheta
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)
        x_loc = rx * math.cos(theta)
        y_loc = ry * math.sin(theta)
        return Point(
            center.x + cos_phi * x_loc - sin_phi * y_loc,
            center.y + sin_phi * x_loc + cos_phi * y_loc,
        )

    def derivative_at(self, t: float) -> Point:
        cp = self.center_parameterization()
        if cp is None:
            return self.end - self.start
        _, rx, ry, phi, theta1, dtheta = cp
        theta = theta1 + t * dtheta
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)
        dx_loc = -rx * math.sin(theta) * dtheta
        dy_loc = ry * math.cos(theta) * dtheta
        return Point(
            cos_phi * dx_loc - sin_phi * dy_loc,
            sin_phi * dx_loc + cos_phi * dy_loc,
        )

    def second_derivative_at(self, t: float) -> Point:
        cp = self.center_parameterization()
        if cp is None:
            return Point(0.0, 0.0)
        _, rx, ry, phi, theta1, dtheta = cp
        theta = theta1 + t * dtheta
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)
        dtheta2 = dtheta * dtheta
        ddx_loc = -rx * math.cos(theta) * dtheta2
        ddy_loc = -ry * math.sin(theta) * dtheta2
        return Point(
            cos_phi * ddx_loc - sin_phi * ddy_loc,
            sin_phi * ddx_loc + cos_phi * ddy_loc,
        )

    def to_cubics(self, max_angle_rad: float = math.pi / 2.0) -> list[CubicBezier]:
        """Convert elliptical arc to an accurate list of cubic Bezier curves."""
        cp = self.center_parameterization()
        if cp is None:
            return []
        center, rx, ry, phi, theta1, dtheta = cp
        n_segs = max(1, int(math.ceil(abs(dtheta) / max_angle_rad)))
        delta = dtheta / n_segs
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)

        def map_pt(x_l: float, y_l: float) -> Point:
            return Point(
                center.x + cos_phi * x_l - sin_phi * y_l,
                center.y + sin_phi * x_l + cos_phi * y_l,
            )

        alpha = (4.0 / 3.0) * math.tan(delta / 4.0)
        cubics: list[CubicBezier] = []
        for i in range(n_segs):
            a1 = theta1 + i * delta
            a2 = a1 + delta
            c1, s1 = math.cos(a1), math.sin(a1)
            c2, s2 = math.cos(a2), math.sin(a2)
            p0 = self.start if i == 0 else cubics[-1].end
            p1 = map_pt(rx * (c1 - alpha * s1), ry * (s1 + alpha * c1))
            p2 = map_pt(rx * (c2 + alpha * s2), ry * (s2 - alpha * c2))
            p3 = self.end if i == n_segs - 1 else map_pt(rx * c2, ry * s2)
            cubics.append(CubicBezier(p0, p1, p2, p3))
        return cubics

    def reversed(self) -> ArcSegment:
        return ArcSegment(
            self.end,
            self.rx,
            self.ry,
            self.x_axis_rotation_deg,
            self.large_arc,
            not self.sweep,
            self.start,
        )

    def transform(self, m: Matrix2D) -> Segment:
        """Transform an elliptical arc exactly under any 2D affine Matrix2D."""
        p0 = m.apply(self.start)
        p1 = m.apply(self.end)
        cp = self.center_parameterization()
        if cp is None:
            return LineSegment(p0, p1)

        _, rx, ry, phi, _, _ = cp
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)
        # Image of semi-axes under linear part of m
        ux, uy = m.apply_vector(rx * cos_phi, rx * sin_phi)
        vx, vy = m.apply_vector(-ry * sin_phi, ry * cos_phi)
        u = Point(ux, uy)
        v = Point(vx, vy)

        # Diagonalize quadratic form |u cos t + v sin t|^2
        u2 = u.norm_sq()
        v2 = v.norm_sq()
        uv = u.dot(v)
        if abs(uv) <= 1e-12 and abs(u2 - v2) <= 1e-12:
            new_rx = math.sqrt(u2)
            new_ry = math.sqrt(v2)
            new_phi_deg = 0.0
        else:
            theta0 = 0.5 * math.atan2(2.0 * uv, u2 - v2)
            c0, s0 = math.cos(theta0), math.sin(theta0)
            axis_a = u * c0 + v * s0
            axis_b = -u * s0 + v * c0
            new_rx = axis_a.norm()
            new_ry = axis_b.norm()
            new_phi_deg = math.degrees(axis_a.angle())

        if new_rx <= EPS or new_ry <= EPS or abs(m.determinant()) <= 1e-12:
            return LineSegment(p0, p1)

        new_sweep = self.sweep if m.determinant() >= 0 else not self.sweep
        return ArcSegment(
            start=p0,
            rx=new_rx,
            ry=new_ry,
            x_axis_rotation_deg=new_phi_deg,
            large_arc=self.large_arc,
            sweep=new_sweep,
            end=p1,
        )

    def to_svg_cmd(self, precision: int = 6) -> str:
        return (
            f"A {_fmt_num(self.rx, precision)} {_fmt_num(self.ry, precision)} "
            f"{_fmt_num(self.x_axis_rotation_deg, precision)} "
            f"{1 if self.large_arc else 0} {1 if self.sweep else 0} "
            f"{_fmt_num(self.end.x, precision)} {_fmt_num(self.end.y, precision)}"
        )


Segment = Union[LineSegment, QuadraticBezier, CubicBezier, ArcSegment]


@dataclass(frozen=True, slots=True)
class Subpath:
    """Contiguous sequence of SVG path segments starting with a MoveTo."""

    start: Point
    segments: tuple[Segment, ...]
    closed: bool = False

    @property
    def end(self) -> Point:
        if not self.segments:
            return self.start
        return self.segments[-1].end

    def transform(self, m: Matrix2D) -> Subpath:
        new_start = m.apply(self.start)
        new_segs = tuple(seg.transform(m) for seg in self.segments)
        return Subpath(start=new_start, segments=new_segs, closed=self.closed)

    def to_d(self, precision: int = 6) -> str:
        parts = [f"M {_fmt_num(self.start.x, precision)} {_fmt_num(self.start.y, precision)}"]
        for seg in self.segments:
            parts.append(seg.to_svg_cmd(precision))
        if self.closed and (not self.segments or not isinstance(self.segments[-1], LineSegment) or not self.segments[-1].is_close):
            parts.append("Z")
        return " ".join(parts)


def _tokenize_path_d(d: str) -> list[tuple[str, list[float]]]:
    """Tokenize SVG path d-string strictly according to SVG path grammar."""
    commands: list[tuple[str, list[float]]] = []
    n = len(d)
    i = 0

    def skip_ws_comma(idx: int) -> int:
        while idx < n and (d[idx].isspace() or d[idx] == ","):
            idx += 1
        return idx

    current_cmd: str | None = None
    while i < n:
        i = skip_ws_comma(i)
        if i >= n:
            break
        ch = d[i]
        if ch in _CMD_CHARS:
            current_cmd = ch
            i += 1
            if ch in ("Z", "z"):
                commands.append((ch, []))
                continue
        elif current_cmd is None:
            raise ValueError(f"Path data must start with a command, got {ch!r} at index {i}")
        else:
            # Implicit continuation: M -> L, m -> l
            if current_cmd == "M":
                current_cmd = "L"
            elif current_cmd == "m":
                current_cmd = "l"

        sig = _CMD_SIGNATURES[current_cmd.upper()]
        if not sig:
            continue

        args: list[float] = []
        for kind in sig:
            i = skip_ws_comma(i)
            if i >= n:
                raise ValueError(f"Unexpected end of path while parsing {current_cmd!r}")
            if kind == "f":
                if d[i] not in ("0", "1"):
                    raise ValueError(f"Expected arc flag 0 or 1 at index {i}, got {d[i]!r}")
                args.append(float(int(d[i])))
                i += 1
            else:
                m = _NUM_TOKEN_RE.match(d, i)
                if m is None:
                    raise ValueError(f"Expected number for {current_cmd!r} at index {i}: {d[i:i+12]!r}")
                args.append(float(m.group(0)))
                i = m.end()
        commands.append((current_cmd, args))

    return commands


@dataclass(frozen=True, slots=True)
class SVGPath:
    """Complete parsed SVG path containing one or more subpaths."""

    subpaths: tuple[Subpath, ...]

    @classmethod
    def from_d(cls, d: str) -> SVGPath:
        """Parse an SVG `d` path string into canonical Subpaths and Segments."""
        tokens = _tokenize_path_d(d)
        subpaths: list[Subpath] = []

        curr = Point(0.0, 0.0)
        sub_start = Point(0.0, 0.0)
        curr_segs: list[Segment] = []
        has_subpath = False
        last_cmd: str | None = None
        last_quad_ctrl: Point | None = None
        last_cubic_ctrl: Point | None = None

        def flush_subpath(closed: bool = False) -> None:
            nonlocal curr_segs, has_subpath
            if has_subpath:
                subpaths.append(Subpath(start=sub_start, segments=tuple(curr_segs), closed=closed))
                curr_segs = []
                has_subpath = False

        for cmd, args in tokens:
            is_rel = cmd.islower()
            ucmd = cmd.upper()

            if ucmd == "M":
                flush_subpath(closed=False)
                nx, ny = args[0], args[1]
                if is_rel:
                    nx += curr.x
                    ny += curr.y
                curr = Point(nx, ny)
                sub_start = curr
                has_subpath = True
                last_quad_ctrl = None
                last_cubic_ctrl = None

            elif ucmd == "L":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                nx, ny = args[0], args[1]
                if is_rel:
                    nx += curr.x
                    ny += curr.y
                nxt = Point(nx, ny)
                curr_segs.append(LineSegment(curr, nxt))
                curr = nxt
                last_quad_ctrl = None
                last_cubic_ctrl = None

            elif ucmd == "H":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                nx = args[0] + (curr.x if is_rel else 0.0)
                nxt = Point(nx, curr.y)
                curr_segs.append(LineSegment(curr, nxt))
                curr = nxt
                last_quad_ctrl = None
                last_cubic_ctrl = None

            elif ucmd == "V":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ny = args[0] + (curr.y if is_rel else 0.0)
                nxt = Point(curr.x, ny)
                curr_segs.append(LineSegment(curr, nxt))
                curr = nxt
                last_quad_ctrl = None
                last_cubic_ctrl = None

            elif ucmd == "C":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ox, oy = (curr.x, curr.y) if is_rel else (0.0, 0.0)
                c1 = Point(args[0] + ox, args[1] + oy)
                c2 = Point(args[2] + ox, args[3] + oy)
                nxt = Point(args[4] + ox, args[5] + oy)
                curr_segs.append(CubicBezier(curr, c1, c2, nxt))
                curr = nxt
                last_cubic_ctrl = c2
                last_quad_ctrl = None

            elif ucmd == "S":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ox, oy = (curr.x, curr.y) if is_rel else (0.0, 0.0)
                if last_cmd in ("C", "c", "S", "s") and last_cubic_ctrl is not None:
                    c1 = Point(2.0 * curr.x - last_cubic_ctrl.x, 2.0 * curr.y - last_cubic_ctrl.y)
                else:
                    c1 = curr
                c2 = Point(args[0] + ox, args[1] + oy)
                nxt = Point(args[2] + ox, args[3] + oy)
                curr_segs.append(CubicBezier(curr, c1, c2, nxt))
                curr = nxt
                last_cubic_ctrl = c2
                last_quad_ctrl = None

            elif ucmd == "Q":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ox, oy = (curr.x, curr.y) if is_rel else (0.0, 0.0)
                c = Point(args[0] + ox, args[1] + oy)
                nxt = Point(args[2] + ox, args[3] + oy)
                curr_segs.append(QuadraticBezier(curr, c, nxt))
                curr = nxt
                last_quad_ctrl = c
                last_cubic_ctrl = None

            elif ucmd == "T":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ox, oy = (curr.x, curr.y) if is_rel else (0.0, 0.0)
                if last_cmd in ("Q", "q", "T", "t") and last_quad_ctrl is not None:
                    c = Point(2.0 * curr.x - last_quad_ctrl.x, 2.0 * curr.y - last_quad_ctrl.y)
                else:
                    c = curr
                nxt = Point(args[0] + ox, args[1] + oy)
                curr_segs.append(QuadraticBezier(curr, c, nxt))
                curr = nxt
                last_quad_ctrl = c
                last_cubic_ctrl = None

            elif ucmd == "A":
                if not has_subpath:
                    has_subpath = True
                    sub_start = curr
                ox, oy = (curr.x, curr.y) if is_rel else (0.0, 0.0)
                rx, ry, rot, large_flag, sweep_flag, x, y = args
                nxt = Point(x + ox, y + oy)
                if rx == 0.0 or ry == 0.0:
                    curr_segs.append(LineSegment(curr, nxt))
                else:
                    curr_segs.append(
                        ArcSegment(
                            start=curr,
                            rx=abs(rx),
                            ry=abs(ry),
                            x_axis_rotation_deg=rot,
                            large_arc=bool(large_flag),
                            sweep=bool(sweep_flag),
                            end=nxt,
                        )
                    )
                curr = nxt
                last_quad_ctrl = None
                last_cubic_ctrl = None

            elif ucmd == "Z":
                if has_subpath:
                    if not curr.almost_equal(sub_start, tol=1e-9):
                        curr_segs.append(LineSegment(curr, sub_start, is_close=True))
                    elif curr_segs and isinstance(curr_segs[-1], LineSegment):
                        last = curr_segs[-1]
                        curr_segs[-1] = LineSegment(last.start, sub_start, is_close=True)
                    curr = sub_start
                    flush_subpath(closed=True)
                last_quad_ctrl = None
                last_cubic_ctrl = None

            last_cmd = cmd

        flush_subpath(closed=False)
        return cls(subpaths=tuple(subpaths))

    @classmethod
    def from_rect(
        cls,
        x: float,
        y: float,
        width: float,
        height: float,
        rx: float = 0.0,
        ry: float = 0.0,
    ) -> SVGPath:
        if width < 0 or height < 0:
            raise ValueError("Rect width and height must be non-negative")
        if rx == 0.0 and ry > 0.0:
            rx = ry
        elif ry == 0.0 and rx > 0.0:
            ry = rx
        rx = min(abs(rx), width * 0.5)
        ry = min(abs(ry), height * 0.5)

        if rx <= EPS or ry <= EPS:
            p0 = Point(x, y)
            p1 = Point(x + width, y)
            p2 = Point(x + width, y + height)
            p3 = Point(x, y + height)
            segs: tuple[Segment, ...] = (
                LineSegment(p0, p1),
                LineSegment(p1, p2),
                LineSegment(p2, p3),
                LineSegment(p3, p0, is_close=True),
            )
            return cls(subpaths=(Subpath(start=p0, segments=segs, closed=True),))

        p_start = Point(x + rx, y)
        p_tr1 = Point(x + width - rx, y)
        p_tr2 = Point(x + width, y + ry)
        p_br1 = Point(x + width, y + height - ry)
        p_br2 = Point(x + width - rx, y + height)
        p_bl1 = Point(x + rx, y + height)
        p_bl2 = Point(x, y + height - ry)
        p_tl1 = Point(x, y + ry)
        segs = (
            LineSegment(p_start, p_tr1),
            ArcSegment(p_tr1, rx, ry, 0.0, False, True, p_tr2),
            LineSegment(p_tr2, p_br1),
            ArcSegment(p_br1, rx, ry, 0.0, False, True, p_br2),
            LineSegment(p_br2, p_bl1),
            ArcSegment(p_bl1, rx, ry, 0.0, False, True, p_bl2),
            LineSegment(p_bl2, p_tl1),
            ArcSegment(p_tl1, rx, ry, 0.0, False, True, p_start),
        )
        return cls(subpaths=(Subpath(start=p_start, segments=segs, closed=True),))

    @classmethod
    def from_ellipse(cls, cx: float, cy: float, rx: float, ry: float) -> SVGPath:
        rx, ry = abs(rx), abs(ry)
        p_right = Point(cx + rx, cy)
        p_left = Point(cx - rx, cy)
        segs: tuple[Segment, ...] = (
            ArcSegment(p_right, rx, ry, 0.0, False, True, p_left),
            ArcSegment(p_left, rx, ry, 0.0, False, True, p_right),
        )
        return cls(subpaths=(Subpath(start=p_right, segments=segs, closed=True),))

    @classmethod
    def from_circle(cls, cx: float, cy: float, r: float) -> SVGPath:
        return cls.from_ellipse(cx, cy, r, r)

    @classmethod
    def from_line(cls, x1: float, y1: float, x2: float, y2: float) -> SVGPath:
        p0, p1 = Point(x1, y1), Point(x2, y2)
        return cls(subpaths=(Subpath(start=p0, segments=(LineSegment(p0, p1),), closed=False),))

    @classmethod
    def from_points(cls, points: Sequence[Point], closed: bool = False) -> SVGPath:
        if not points:
            return cls(subpaths=())
        segs: list[Segment] = [
            LineSegment(points[i], points[i + 1]) for i in range(len(points) - 1)
        ]
        if closed and len(points) > 1 and not points[-1].almost_equal(points[0], tol=1e-9):
            segs.append(LineSegment(points[-1], points[0], is_close=True))
        return cls(subpaths=(Subpath(start=points[0], segments=tuple(segs), closed=closed),))

    @property
    def segments(self) -> list[Segment]:
        return [seg for sp in self.subpaths for seg in sp.segments]

    def transform(self, m: Matrix2D) -> SVGPath:
        if m.is_identity():
            return self
        return SVGPath(subpaths=tuple(sp.transform(m) for sp in self.subpaths))

    def to_d(self, precision: int = 6) -> str:
        return " ".join(sp.to_d(precision) for sp in self.subpaths)
