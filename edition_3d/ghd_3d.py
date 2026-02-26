"""
3D Swept Volume Dataset Generator  –  ghd_3d.py
================================================
Based on Edition 5 / Edition 7 GHD Dynamic Scaling Method
Extended to 3D rigid-body motion.

Core innovations (mirrors Ed5/Ed7 philosophy):
  ⭐ Shape always fills ~60 % of voxel grid  →  true scale invariance
  ⭐ Combined 3D bounding box of start + end  →  dynamic scale factor
  ⭐ SLERP rotation interpolation (generalisees Ed5's linear angle interp)
  ⭐ Union of per-step occupancies  →  swept volume
  ⭐ OBJ export via marching cubes (scikit-image) or cube-mesh fallback

Dataset format (compressed NPZ per sample):
  start_voxel  : [V, V, V]  uint8   –  shape occupancy at start pose
  end_voxel    : [V, V, V]  uint8   –  shape occupancy at end pose
  swept_voxel  : [V, V, V]  uint8   –  swept volume (union along path)
  delta_pose   : [6]        float32 –  (dx,dy,dz)/bbox_size, (droll,dpitch,dyaw)/π
  scale_factor : [1]        float32 –  voxels / mm
  shape_id     : [1]        int8    –  shape type index  (0=box … 9=hollow_cyl)

3D shapes (analogues of the 2D L/T/U/rect/triangle library + new):
  0  Box           – rectangular cuboid
  1  L-beam        – extrusion of L cross-section along Z
  2  T-beam        – extrusion of T cross-section along Z
  3  U-channel     – extrusion of U cross-section along Z
  4  Tri-prism     – extrusion of isosceles triangle along Z
  5  Cylinder      – circular cross-section along Z
  6  Ellipsoid     ★ truly 3D (not extruded); 3 independent semi-axes a,b,c
  7  I-beam        – H/I cross-section (top+bottom flanges + web) along Z
  8  Plus/cross    – + cross-section along Z; 4-fold XY symmetry
  9  Hollow cyl    – annular tube (outer radius r_out, inner void r_in) along Z

Shape diversity rationale:
  Original 6 shapes are all Z-extrusions → rotation around X/Y is non-trivial
  but rotation around Z only changes the cross-section orientation.
  New shapes add:
    • Truly 3D asymmetry  (Ellipsoid: all 3 rotation axes matter equally)
    • Hollow interior     (HollowCylinder: inner void not swept)
    • Symmetric flanges   (IBeam: swept volume grows in both Y directions)
    • Non-rectangular arms(PlusCross: diagonal rotations create complex sweeps)

Usage:
  python ghd_3d.py           # generate full dataset (20 000 samples)
  python ghd_3d.py test      # quick test (5 samples + OBJ + slice-plots)
"""

import numpy as np
import os
import json
from dataclasses import dataclass
from typing import Dict, Tuple

from tqdm import tqdm
import matplotlib.pyplot as plt

# ── optional imports (graceful fallback) ──────────────────────────────────────
try:
    from scipy.spatial.transform import Rotation, Slerp
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[WARNING] scipy not found – falling back to linear Euler interpolation")

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("[WARNING] scikit-image not found – OBJ export uses cube-mesh fallback")


# =============================================================================
#  Pose
# =============================================================================

@dataclass
class Pose3D:
    """6-DOF rigid-body pose: translation + ZYX Euler angles (yaw-pitch-roll)."""
    x: float
    y: float
    z: float
    roll:  float   # rotation about X  (applied last  in intrinsic ZYX)
    pitch: float   # rotation about Y
    yaw:   float   # rotation about Z  (applied first in intrinsic ZYX)

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z,
                         self.roll, self.pitch, self.yaw], dtype=np.float64)

    def get_R(self) -> np.ndarray:
        """Return 3×3 rotation matrix  (local → world)."""
        if HAS_SCIPY:
            return Rotation.from_euler(
                'ZYX', [self.yaw, self.pitch, self.roll]).as_matrix()
        # Manual fallback
        cy, sy = np.cos(self.yaw),   np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        cr, sr = np.cos(self.roll),  np.sin(self.roll)
        Rz = np.array([[cy, -sy, 0], [sy,  cy, 0], [0, 0, 1]])
        Ry = np.array([[cp,  0, sp], [0,   1,  0], [-sp, 0, cp]])
        Rx = np.array([[1,   0,  0], [0,  cr, -sr], [0, sr, cr]])
        return Rz @ Ry @ Rx

    def transform_pts(self, pts_local: np.ndarray) -> np.ndarray:
        """Local → World.  pts_local : [N, 3]  →  [N, 3]"""
        R = self.get_R()
        t = np.array([self.x, self.y, self.z])
        return (R @ pts_local.T).T + t

    def inv_transform_pts(self, pts_world: np.ndarray) -> np.ndarray:
        """World → Local.  pts_world : [N, 3]  →  [N, 3]"""
        R = self.get_R()
        t = np.array([self.x, self.y, self.z])
        return (R.T @ (pts_world - t).T).T


# =============================================================================
#  3D Shape classes
# =============================================================================

class Box3D:
    """Rectangular cuboid: x∈[-w/2,w/2], y∈[-h/2,h/2], z∈[-d/2,d/2]"""
    name = 'box'

    def __init__(self, w: float, h: float, d: float):
        self.hw, self.hh, self.hd = w / 2, h / 2, d / 2

    def corner_verts(self) -> np.ndarray:
        hw, hh, hd = self.hw, self.hh, self.hd
        return np.array([
            [ hw,  hh,  hd], [-hw,  hh,  hd], [-hw, -hh,  hd], [ hw, -hh,  hd],
            [ hw,  hh, -hd], [-hw,  hh, -hd], [-hw, -hh, -hd], [ hw, -hh, -hd],
        ])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        return ((np.abs(pts[:, 0]) <= self.hw) &
                (np.abs(pts[:, 1]) <= self.hh) &
                (np.abs(pts[:, 2]) <= self.hd))


class LBeam3D:
    """
    L-beam: extrusion of L cross-section along Z.
    Cross-section (XY):
        ####          ← vertical strip  (left)
        ########      ← horizontal strip (bottom)
    """
    name = 'L_beam'

    def __init__(self, w: float, h: float, d: float, t: float = 0.25):
        self.hw, self.hh, self.hd = w / 2, h / 2, d / 2
        self.tw = t * w   # wall thickness in X
        self.th = t * h   # wall thickness in Y

    def corner_verts(self) -> np.ndarray:
        hw, hh, hd = self.hw, self.hh, self.hd
        xs = [-hw, -hw + self.tw, -hw + self.tw,  hw,  hw, -hw]
        ys = [ hh,  hh,          -hh + self.th, -hh + self.th, -hh, -hh]
        bot = [[x, y, -hd] for x, y in zip(xs, ys)]
        top = [[x, y,  hd] for x, y in zip(xs, ys)]
        return np.array(bot + top)

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok  = np.abs(pts[:, 2]) <= self.hd
        vert   = ((pts[:, 0] >= -self.hw) & (pts[:, 0] <= -self.hw + self.tw) &
                  (np.abs(pts[:, 1]) <= self.hh))
        horiz  = ((np.abs(pts[:, 0]) <= self.hw) &
                  (pts[:, 1] >= -self.hh) & (pts[:, 1] <= -self.hh + self.th))
        return hd_ok & (vert | horiz)


class TBeam3D:
    """
    T-beam: extrusion of T cross-section along Z.
    Cross-section (XY):
        ########   ← flange (top)
           ##      ← web (vertical stem)
           ##
    """
    name = 'T_beam'

    def __init__(self, fw: float, h: float, d: float, t: float = 0.25):
        self.hfw = fw / 2
        self.hh  = h  / 2
        self.hd  = d  / 2
        self.tw  = t * fw   # web width
        self.th  = t * h    # flange thickness

    def corner_verts(self) -> np.ndarray:
        hfw, hh, hd = self.hfw, self.hh, self.hd
        wh = self.tw / 2
        xs = [-hfw, hfw, hfw, wh, wh, -wh, -wh, -hfw]
        ys = [hh - self.th, hh - self.th, hh, hh, -hh, -hh, hh, hh]
        bot = [[x, y, -hd] for x, y in zip(xs, ys)]
        top = [[x, y,  hd] for x, y in zip(xs, ys)]
        return np.array(bot + top)

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok  = np.abs(pts[:, 2]) <= self.hd
        flange = ((np.abs(pts[:, 0]) <= self.hfw) &
                  (pts[:, 1] >= self.hh - self.th) & (pts[:, 1] <= self.hh))
        web    = ((np.abs(pts[:, 0]) <= self.tw / 2) &
                  (np.abs(pts[:, 1]) <= self.hh))
        return hd_ok & (flange | web)


class UChannel3D:
    """
    U-channel: extrusion of U cross-section along Z.
    Cross-section (XY):
        #      #   ← two side walls
        ########   ← bottom bar
    """
    name = 'U_channel'

    def __init__(self, w: float, h: float, d: float, t: float = 0.25):
        self.hw, self.hh, self.hd = w / 2, h / 2, d / 2
        self.tw = t * w
        self.th = t * h

    def corner_verts(self) -> np.ndarray:
        hw, hh, hd = self.hw, self.hh, self.hd
        xs = [-hw,  hw,  hw,  hw - self.tw,  hw - self.tw,
              -hw + self.tw, -hw + self.tw, -hw]
        ys = [-hh, -hh,  hh,  hh, -hh + self.th,
              -hh + self.th,  hh,  hh]
        bot = [[x, y, -hd] for x, y in zip(xs, ys)]
        top = [[x, y,  hd] for x, y in zip(xs, ys)]
        return np.array(bot + top)

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok = np.abs(pts[:, 2]) <= self.hd
        left  = ((pts[:, 0] >= -self.hw) & (pts[:, 0] <= -self.hw + self.tw) &
                 (np.abs(pts[:, 1]) <= self.hh))
        right = ((pts[:, 0] >=  self.hw - self.tw) & (pts[:, 0] <= self.hw) &
                 (np.abs(pts[:, 1]) <= self.hh))
        bot   = ((np.abs(pts[:, 0]) <= self.hw) &
                 (pts[:, 1] >= -self.hh) & (pts[:, 1] <= -self.hh + self.th))
        return hd_ok & (left | right | bot)


class TriPrism3D:
    """
    Triangular prism: isosceles triangle in XY, extruded along Z.
    Vertices: A=(-base/2, -h/3),  B=(base/2, -h/3),  C=(0, 2h/3)
    """
    name = 'tri_prism'

    def __init__(self, base: float, height: float, depth: float):
        self.hb = base / 2
        self.h1 = -height / 3       # base y-level
        self.h2 =  2 * height / 3   # apex y-level
        self.hd = depth / 2

    def corner_verts(self) -> np.ndarray:
        hb, h1, h2, hd = self.hb, self.h1, self.h2, self.hd
        return np.array([
            [-hb, h1, -hd], [hb, h1, -hd], [0, h2, -hd],
            [-hb, h1,  hd], [hb, h1,  hd], [0, h2,  hd],
        ])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok = np.abs(pts[:, 2]) <= self.hd
        x, y  = pts[:, 0], pts[:, 1]
        hb, h1, h2 = self.hb, self.h1, self.h2

        # Cross-product test (CCW vertices: A, B, C)
        def cross(ax, ay, bx, by, px, py):
            return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

        c1 = cross(-hb, h1,  hb, h1, x, y) >= 0   # A→B (bottom)
        c2 = cross( hb, h1,   0, h2, x, y) >= 0   # B→C (right side)
        c3 = cross(  0, h2, -hb, h1, x, y) >= 0   # C→A (left side)
        return hd_ok & c1 & c2 & c3


class Cylinder3D:
    """Cylinder: circular cross-section (radius r) along Z axis."""
    name = 'cylinder'

    def __init__(self, radius: float, height: float):
        self.r  = radius
        self.hh = height / 2

    def corner_verts(self) -> np.ndarray:
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ring   = np.column_stack([self.r * np.cos(angles),
                                  self.r * np.sin(angles)])
        top = np.column_stack([ring, np.full(8,  self.hh)])
        bot = np.column_stack([ring, np.full(8, -self.hh)])
        return np.vstack([top, bot])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        return ((pts[:, 0] ** 2 + pts[:, 1] ** 2 <= self.r ** 2) &
                (np.abs(pts[:, 2]) <= self.hh))


class Ellipsoid3D:
    """
    Ellipsoid: (x/a)² + (y/b)² + (z/c)² ≤ 1

    ⭐ Only truly 3D (non-extruded) shape in the library.
    Semi-axes a, b, c are independently random, so:
      – rotating around X, Y, or Z each produces a different silhouette
      – swept volume depends meaningfully on all three rotation components
    Covers sphere (a=b=c) as a special case.
    """
    name = 'ellipsoid'

    def __init__(self, a: float, b: float, c: float):
        self.a, self.b, self.c = a, b, c

    def corner_verts(self) -> np.ndarray:
        """Six axial extrema capture the full bounding box."""
        a, b, c = self.a, self.b, self.c
        return np.array([
            [ a, 0, 0], [-a, 0, 0],
            [0,  b, 0], [0, -b, 0],
            [0, 0,  c], [0, 0, -c],
        ])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        return (pts[:, 0] ** 2 / self.a ** 2 +
                pts[:, 1] ** 2 / self.b ** 2 +
                pts[:, 2] ** 2 / self.c ** 2 <= 1.0)


class IBeam3D:
    """
    I-beam (H-beam): extrusion of I/H cross-section along Z.
    Cross-section (XY):
        ########   ← top flange
           ##      ← web (vertical stem)
        ########   ← bottom flange

    Symmetric counterpart to T-beam (flanges on both sides).
    Complex swept volume when rotating around X or Y axis.
    """
    name = 'I_beam'

    def __init__(self, fw: float, h: float, d: float, t: float = 0.25):
        self.hfw = fw / 2   # half flange width
        self.hh  = h  / 2   # half total height
        self.hd  = d  / 2   # half extrusion depth
        self.tw  = t * fw   # web width
        self.tf  = t * h    # flange thickness

    def corner_verts(self) -> np.ndarray:
        hfw, hh, hd = self.hfw, self.hh, self.hd
        return np.array([
            [-hfw, -hh, -hd], [ hfw, -hh, -hd],
            [-hfw,  hh, -hd], [ hfw,  hh, -hd],
            [-hfw, -hh,  hd], [ hfw, -hh,  hd],
            [-hfw,  hh,  hd], [ hfw,  hh,  hd],
        ])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok  = np.abs(pts[:, 2]) <= self.hd
        top_fl = ((np.abs(pts[:, 0]) <= self.hfw) &
                  (pts[:, 1] >= self.hh - self.tf) & (pts[:, 1] <= self.hh))
        bot_fl = ((np.abs(pts[:, 0]) <= self.hfw) &
                  (pts[:, 1] >= -self.hh) & (pts[:, 1] <= -self.hh + self.tf))
        web    = ((np.abs(pts[:, 0]) <= self.tw / 2) &
                  (np.abs(pts[:, 1]) <= self.hh))
        return hd_ok & (top_fl | bot_fl | web)


class PlusCross3D:
    """
    Plus/cross shape: extrusion of + cross-section along Z.
    Cross-section (XY):  horizontal arm ∪ vertical arm

    4-fold rotational symmetry in XY-plane but lacks diagonal coverage.
    Rotating 45° produces a ×-shaped silhouette → complex swept volume.
    arm_length : full span of each arm (tip to tip through centre)
    arm_width  : width of each arm bar
    """
    name = 'plus_cross'

    def __init__(self, arm_length: float, arm_width: float, depth: float):
        self.hl = arm_length / 2   # half arm length (centre to tip)
        self.hw = arm_width  / 2   # half arm width
        self.hd = depth / 2

    def corner_verts(self) -> np.ndarray:
        """Tips of both arms + depth give the bounding box extrema."""
        hl, hw, hd = self.hl, self.hw, self.hd
        tips = np.array([
            [ hl,  hw, -hd], [ hl, -hw, -hd],
            [-hl,  hw, -hd], [-hl, -hw, -hd],
            [ hw,  hl, -hd], [-hw,  hl, -hd],
            [ hw, -hl, -hd], [-hw, -hl, -hd],
            [ hl,  hw,  hd], [ hl, -hw,  hd],
            [-hl,  hw,  hd], [-hl, -hw,  hd],
            [ hw,  hl,  hd], [-hw,  hl,  hd],
            [ hw, -hl,  hd], [-hw, -hl,  hd],
        ])
        return tips

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        hd_ok = np.abs(pts[:, 2]) <= self.hd
        horiz = (np.abs(pts[:, 0]) <= self.hl) & (np.abs(pts[:, 1]) <= self.hw)
        vert  = (np.abs(pts[:, 0]) <= self.hw) & (np.abs(pts[:, 1]) <= self.hl)
        return hd_ok & (horiz | vert)


class HollowCylinder3D:
    """
    Hollow cylinder (tube): outer radius r_out, inner void radius r_in, along Z.

    The hollow interior is never occupied → its swept volume is more complex
    than a solid cylinder (model must predict the inner boundary too).
    r_in / r_out in [0.4, 0.7] gives a thick-walled tube.
    """
    name = 'hollow_cyl'

    def __init__(self, r_out: float, r_in: float, height: float):
        self.r_out2 = r_out ** 2
        self.r_in2  = r_in  ** 2
        self.hh     = height / 2
        self._r_out = r_out   # kept for corner_verts

    def corner_verts(self) -> np.ndarray:
        """Outer ring defines the bounding box."""
        r = self._r_out
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ring = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
        top = np.column_stack([ring, np.full(8,  self.hh)])
        bot = np.column_stack([ring, np.full(8, -self.hh)])
        return np.vstack([top, bot])

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
        return (r2 >= self.r_in2) & (r2 <= self.r_out2) & (np.abs(pts[:, 2]) <= self.hh)


# ── shape registry ────────────────────────────────────────────────────────────
SHAPE_CLASSES = [
    Box3D, LBeam3D, TBeam3D, UChannel3D, TriPrism3D, Cylinder3D,  # original 6
    Ellipsoid3D, IBeam3D, PlusCross3D, HollowCylinder3D,           # new 4
]
SHAPE_NAMES = [cls.name for cls in SHAPE_CLASSES]


def _make_shape(shape_id: int, scale: float):
    """
    Instantiate a shape by ID.  Nominal size ≈ 100 mm × scale.
    Random aspect ratios / wall thicknesses are sampled internally.

    IDs 0-5 : original shapes (extrusions along Z)
    IDs 6-9 : new shapes for richer dataset diversity
    """
    base = 100.0 * scale
    rng  = np.random.uniform

    if shape_id == 0:    # Box
        return Box3D(base * rng(0.5, 2.5), base, base * rng(0.5, 2.5))
    elif shape_id == 1:  # L-beam
        return LBeam3D(base, base, base * rng(0.5, 2.0), t=rng(0.15, 0.35))
    elif shape_id == 2:  # T-beam
        return TBeam3D(base, base, base * rng(0.5, 2.0), t=rng(0.15, 0.35))
    elif shape_id == 3:  # U-channel
        return UChannel3D(base, base, base * rng(0.5, 2.0), t=rng(0.15, 0.35))
    elif shape_id == 4:  # Tri-prism
        return TriPrism3D(base, base, base * rng(0.5, 2.0))
    elif shape_id == 5:  # Cylinder
        return Cylinder3D(base * 0.5, base * rng(0.5, 2.5))
    elif shape_id == 6:  # Ellipsoid – 3 independent semi-axes → truly 3D asymmetric
        return Ellipsoid3D(base * rng(0.3, 1.5),
                           base * rng(0.3, 1.5),
                           base * rng(0.3, 1.5))
    elif shape_id == 7:  # I-beam (H-beam) – symmetric flanges top + bottom
        return IBeam3D(base, base, base * rng(0.5, 2.0), t=rng(0.15, 0.35))
    elif shape_id == 8:  # Plus/cross – 4-fold XY symmetry, complex diagonal sweeps
        arm_len = base * rng(0.8, 1.5)
        arm_w   = base * rng(0.15, 0.40)
        return PlusCross3D(arm_len, arm_w, base * rng(0.5, 2.0))
    elif shape_id == 9:  # Hollow cylinder (tube) – inner void complicates swept volume
        r_out = base * 0.5
        r_in  = r_out * rng(0.40, 0.70)
        return HollowCylinder3D(r_out, r_in, base * rng(0.5, 2.5))
    raise ValueError(f"Unknown shape_id {shape_id}")


# =============================================================================
#  Dynamic Scaling 3D Generator
# =============================================================================

class DynamicScaling3DGenerator:
    """
    3D Swept Volume Dataset Generator with Dynamic Scaling.

    Design (identical philosophy to Edition 5 / Edition 7):
    ─────────────────────────────────────────────────────────
    1. Compute combined 3D bounding box of the shape at start + end pose.
    2. Derive scale_factor (voxels/mm) so the combined bbox fills
       target_ratio of the voxel grid  →  objects always ~60 % of grid.
    3. Interpolate the path start→end using SLERP (rotations) + LERP (position)
       with adaptive step count (same formula as Ed5: max(50, min(200, dist/5))).
    4. Union of per-step voxel occupancies  →  swept volume.
    5. Normalise delta_pose by bbox_size (translation) and π (rotation),
       matching the normalisation used in Ed5/Ed7.
    """

    def __init__(self,
                 voxel_size:   int   = 64,
                 target_ratio: float = 0.6,
                 interp_steps: int   = 100):
        self.V            = voxel_size
        self.target_ratio = target_ratio
        self.target_vox   = int(voxel_size * target_ratio)   # ≈ 38 for V=64
        self.interp_steps = interp_steps

        # Pre-compute [V³, 3] voxel-centre positions, centred at origin (voxel units)
        idx = np.arange(voxel_size, dtype=np.float32)
        zz, yy, xx = np.meshgrid(idx, idx, idx, indexing='ij')
        centres = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
        self.vox_centres = centres - voxel_size / 2.0   # [V³, 3]

    # ── bounding-box helpers ──────────────────────────────────────────────────

    def _combined_bbox(self,
                       verts_start: np.ndarray,
                       verts_end:   np.ndarray) -> Tuple[np.ndarray, float]:
        """
        ⭐  Core function (3D analogue of Ed5 compute_combined_bbox).
        Returns (center [3], max_dimension) of the union bounding box.
        """
        all_v  = np.vstack([verts_start, verts_end])
        lo, hi = all_v.min(axis=0), all_v.max(axis=0)
        return (lo + hi) / 2.0, float((hi - lo).max())

    def _scale_factor(self, bbox_size: float) -> float:
        """
        ⭐  Core function (3D analogue of Ed5 compute_scale_factor).
        scale_factor = target_vox / bbox_size   [voxels / mm]
        """
        return self.target_vox / (bbox_size + 1e-6)

    # ── voxelisation ─────────────────────────────────────────────────────────

    def _world_pts(self, bbox_center: np.ndarray, sf: float) -> np.ndarray:
        """
        Convert pre-computed voxel centres (voxel units) to world coordinates (mm).
        Inverse of:  voxel = (world - bbox_center) * sf  +  V/2
        """
        return self.vox_centres / sf + bbox_center   # [V³, 3]

    def _voxelize(self, shape, pose: Pose3D, world_pts: np.ndarray) -> np.ndarray:
        """
        Binary voxel grid [V, V, V] for `shape` at `pose`.
        Strategy:
          1. Transform all voxel-centre world-coords to shape's local frame.
          2. Check each point against the shape's analytic inside-test.
        """
        R = pose.get_R()
        t = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
        local_pts = (R.T @ (world_pts - t).T).T      # [V³, 3]
        inside    = shape.is_inside(local_pts)
        return inside.reshape(self.V, self.V, self.V).astype(np.uint8)

    # ── swept volume ─────────────────────────────────────────────────────────

    def _swept_volume(self,
                      shape,
                      start_pose: Pose3D,
                      end_pose:   Pose3D,
                      world_pts:  np.ndarray,
                      n_steps:    int) -> np.ndarray:
        """
        ⭐  Core function: generate swept volume via path interpolation.

        Like GHD ed5/ed7: interpolate start→end, union all occupancies.
          - Position  : LERP
          - Rotation  : SLERP (scipy) or linear Euler fallback
        """
        start_pos = np.array([start_pose.x, start_pose.y, start_pose.z])
        end_pos   = np.array([end_pose.x,   end_pose.y,   end_pose.z])

        if HAS_SCIPY:
            r0    = Rotation.from_euler('ZYX', [start_pose.yaw, start_pose.pitch, start_pose.roll])
            r1    = Rotation.from_euler('ZYX', [end_pose.yaw,   end_pose.pitch,   end_pose.roll])
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        else:
            # Pre-compute delta Euler (with angular wrap) for fallback
            sa = np.array([start_pose.roll, start_pose.pitch, start_pose.yaw])
            ea = np.array([end_pose.roll,   end_pose.pitch,   end_pose.yaw])
            da = ea - sa
            for k in range(3):
                da[k] = np.arctan2(np.sin(da[k]), np.cos(da[k]))

        swept = np.zeros(self.V ** 3, dtype=bool)

        for i in range(n_steps + 1):
            t     = i / n_steps
            pos_t = (1.0 - t) * start_pos + t * end_pos

            if HAS_SCIPY:
                R_t = slerp(t).as_matrix()
            else:
                angles_t = sa + t * da
                p        = Pose3D(*pos_t, angles_t[0], angles_t[1], angles_t[2])
                R_t      = p.get_R()

            local_pts = (R_t.T @ (world_pts - pos_t).T).T
            swept    |= shape.is_inside(local_pts)

        return swept.reshape(self.V, self.V, self.V).astype(np.uint8)

    # ── sample creation ───────────────────────────────────────────────────────

    def create_sample(self, difficulty: str = 'medium') -> Dict:
        """
        ⭐  Core function: create one labelled 3D sample with dynamic scaling.

        Returns dict with keys:
          start_voxel, end_voxel, swept_voxel  – [V,V,V] uint8
          delta_pose   – [6] float32
          scale_factor – float
          shape_id, shape_name, shape_scale, distance, bbox_size  (metadata)
        """
        scale_ranges = {'easy': (0.8, 1.5), 'medium': (0.3, 3.0), 'hard': (0.05, 10.0)}
        dist_ranges  = {'easy': (10, 200),   'medium': (50, 500),   'hard': (10, 3000)}

        scale_range = scale_ranges[difficulty]
        dist_range  = dist_ranges[difficulty]

        # ── sample shape ──────────────────────────────────────────────────────
        shape_id = int(np.random.randint(0, len(SHAPE_NAMES)))
        scale    = float(np.random.uniform(*scale_range))
        shape    = _make_shape(shape_id, scale)

        # ── sample start pose (random in large workspace) ─────────────────────
        x0, y0, z0 = np.random.uniform(100, 900, 3)
        roll0  = np.random.uniform(0,         2 * np.pi)
        pitch0 = np.random.uniform(-np.pi / 2, np.pi / 2)
        yaw0   = np.random.uniform(0,         2 * np.pi)
        start_pose = Pose3D(x0, y0, z0, roll0, pitch0, yaw0)

        # ── sample end pose (random motion in 3D) ─────────────────────────────
        # Same multi-scale distribution as Ed5 but extended to 3D sphere
        dist  = float(np.random.uniform(*dist_range))
        phi   = np.random.uniform(0, 2 * np.pi)
        theta = float(np.arccos(np.clip(1.0 - 2.0 * np.random.random(), -1.0, 1.0)))

        dx = dist * np.sin(theta) * np.cos(phi)
        dy = dist * np.sin(theta) * np.sin(phi)
        dz = dist * np.cos(theta)

        end_pose = Pose3D(
            x=x0 + dx,  y=y0 + dy,  z=z0 + dz,
            roll  = roll0  + np.random.uniform(-np.pi,    np.pi),
            pitch = pitch0 + np.random.uniform(-np.pi / 2, np.pi / 2),
            yaw   = yaw0   + np.random.uniform(-np.pi,    np.pi),
        )

        # ── ⭐ combined 3D bounding box  (same concept as Ed5) ─────────────────
        verts_s = start_pose.transform_pts(shape.corner_verts())
        verts_e = end_pose.transform_pts(shape.corner_verts())
        bbox_center, bbox_size = self._combined_bbox(verts_s, verts_e)

        # ── ⭐ dynamic scale factor ────────────────────────────────────────────
        sf = self._scale_factor(bbox_size)

        # World positions for every voxel centre (precomputed once per sample)
        wpts = self._world_pts(bbox_center, sf)   # [V³, 3]

        # ── adaptive interpolation steps (same formula as Ed5) ────────────────
        n_steps = max(50, min(200, int(dist / 5)))

        # ── voxel grids ───────────────────────────────────────────────────────
        start_vox  = self._voxelize(shape, start_pose, wpts)
        end_vox    = self._voxelize(shape, end_pose,   wpts)
        swept_vox  = self._swept_volume(shape, start_pose, end_pose, wpts, n_steps)

        # ── ⭐ normalised 6-DOF motion vector  (same concept as Ed5) ──────────
        #    Translation: divide by bbox_size  (scale-invariant)
        #    Rotation:    divide by π           (range [-1, 1])
        dp = end_pose.to_array() - start_pose.to_array()
        for k in range(3, 6):
            dp[k] = np.arctan2(np.sin(dp[k]), np.cos(dp[k]))   # wrap to [-π, π]

        delta_pose = np.array([
            dp[0] / bbox_size,  dp[1] / bbox_size,  dp[2] / bbox_size,
            dp[3] / np.pi,      dp[4] / np.pi,      dp[5] / np.pi,
        ], dtype=np.float32)

        return dict(
            start_voxel  = start_vox,
            end_voxel    = end_vox,
            swept_voxel  = swept_vox,
            delta_pose   = delta_pose,
            scale_factor = np.float32(sf),
            shape_id     = shape_id,
            # ── metadata (not saved to NPZ but used for viz / stats) ──────────
            shape_name   = SHAPE_NAMES[shape_id],
            shape_scale  = scale,
            distance     = dist,
            bbox_size    = bbox_size,
        )

    # ── dataset generation ───────────────────────────────────────────────────

    def generate_dataset(self,
                         n_samples:      int  = 5000,
                         difficulty_dist: Dict = None,
                         save_dir:       str  = 'dataset_3d',
                         vis_every:      int  = 100,
                         obj_every:      int  = 500):
        """Generate and save the full 3D swept-volume dataset."""

        if difficulty_dist is None:
            difficulty_dist = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3}

        os.makedirs(save_dir, exist_ok=True)
        obj_dir = os.path.join(save_dir, 'obj_vis')
        os.makedirs(obj_dir, exist_ok=True)

        print(f"\n{'=' * 64}")
        print("3D Swept Volume Dataset  –  Dynamic Scaling (Ed5/Ed7 style)")
        print(f"{'=' * 64}")
        print(f"  Samples     : {n_samples}")
        print(f"  Voxel grid  : {self.V}³ = {self.V ** 3:,}  voxels")
        print(f"  Target fill : {self.target_ratio * 100:.0f}%  ({self.target_vox} vx)")
        print(f"  Shapes      : {SHAPE_NAMES}")
        print(f"  Difficulty  : {difficulty_dist}")
        print(f"  Save to     : {save_dir}")
        print(f"{'=' * 64}\n")

        stats: Dict = dict(distances=[], bbox_sizes=[], sfs=[], shape_cnt={})

        for i in tqdm(range(n_samples), desc="Generating 3D samples"):
            diff = np.random.choice(list(difficulty_dist.keys()),
                                    p=list(difficulty_dist.values()))
            s = self.create_sample(diff)

            np.savez_compressed(
                os.path.join(save_dir, f'sample_{i:06d}.npz'),
                start_voxel  = s['start_voxel'],
                end_voxel    = s['end_voxel'],
                swept_voxel  = s['swept_voxel'],
                delta_pose   = s['delta_pose'],
                scale_factor = np.array([s['scale_factor']], dtype=np.float32),
                shape_id     = np.array([s['shape_id']],     dtype=np.int8),
            )

            stats['distances'].append(s['distance'])
            stats['bbox_sizes'].append(s['bbox_size'])
            stats['sfs'].append(float(s['scale_factor']))
            n = s['shape_name']
            stats['shape_cnt'][n] = stats['shape_cnt'].get(n, 0) + 1

            if (i + 1) % vis_every == 0:
                self._viz_slices(s, os.path.join(save_dir, f'vis_{i:06d}.png'))

            if (i + 1) % obj_every == 0:
                pfx = os.path.join(obj_dir, f'sample_{i:06d}')
                self.export_obj(s['start_voxel'], f'{pfx}_start.obj')
                self.export_obj(s['end_voxel'],   f'{pfx}_end.obj')
                self.export_obj(s['swept_voxel'], f'{pfx}_swept.obj')

        # ── save stats ────────────────────────────────────────────────────────
        dist_arr = np.array(stats['distances'])
        bbox_arr = np.array(stats['bbox_sizes'])
        sf_arr   = np.array(stats['sfs'])

        stats_out = dict(
            n_samples          = n_samples,
            voxel_size         = self.V,
            shape_distribution = stats['shape_cnt'],
            distance = dict(min=float(dist_arr.min()), max=float(dist_arr.max()),
                            mean=float(dist_arr.mean()), std=float(dist_arr.std()),
                            p50=float(np.percentile(dist_arr, 50)),
                            p95=float(np.percentile(dist_arr, 95))),
            bbox_size = dict(min=float(bbox_arr.min()), max=float(bbox_arr.max()),
                             mean=float(bbox_arr.mean())),
            scale_factor = dict(min=float(sf_arr.min()), max=float(sf_arr.max()),
                                mean=float(sf_arr.mean())),
        )

        with open(os.path.join(save_dir, 'stats.json'), 'w') as f:
            json.dump(stats_out, f, indent=2)

        print(f"\n{'=' * 64}")
        print("Generation complete!")
        print(f"  Shape distribution : {stats['shape_cnt']}")
        print(f"  Distance range     : [{stats_out['distance']['min']:.1f},"
              f" {stats_out['distance']['max']:.1f}] mm")
        print(f"  Scale-factor range : [{stats_out['scale_factor']['min']:.4f},"
              f" {stats_out['scale_factor']['max']:.4f}]")
        print(f"{'=' * 64}\n")

    # ── visualisation ─────────────────────────────────────────────────────────

    def _viz_slices(self, s: Dict, path: str):
        """3-plane slice view (XY / XZ / YZ) for start, end, swept voxels."""
        mid = self.V // 2
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))

        for row, (key, title, cm) in enumerate([
            ('start_voxel', 'Start',  'Blues'),
            ('end_voxel',   'End',    'Greens'),
            ('swept_voxel', 'Swept',  'Reds'),
        ]):
            v = s[key]
            axes[row, 0].imshow(v[mid, :, :], cmap=cm, origin='lower')
            axes[row, 0].set_title(f'{title}  XY-slice  (z={mid})')
            axes[row, 1].imshow(v[:, mid, :], cmap=cm, origin='lower')
            axes[row, 1].set_title(f'{title}  XZ-slice  (y={mid})')
            axes[row, 2].imshow(v[:, :, mid], cmap=cm, origin='lower')
            axes[row, 2].set_title(f'{title}  YZ-slice  (x={mid})')
            for ax in axes[row]:
                ax.axis('off')

        plt.suptitle(
            f"shape={s['shape_name']}  scale={s['shape_scale']:.2f}×  "
            f"dist={s['distance']:.0f} mm  bbox={s['bbox_size']:.0f} mm  "
            f"sf={s['scale_factor']:.4f}  "
            f"swept_fill={s['swept_voxel'].mean() * 100:.1f}%",
            fontsize=9)
        plt.tight_layout()
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()

    # ── OBJ export ────────────────────────────────────────────────────────────

    def export_obj(self, voxels: np.ndarray, filepath: str):
        """Export a voxel grid to an OBJ mesh file."""
        if HAS_SKIMAGE:
            _write_marching_cubes_obj(voxels, filepath)
        else:
            _write_cube_mesh_obj(voxels, filepath)


# =============================================================================
#  OBJ write helpers
# =============================================================================

def _write_marching_cubes_obj(voxels: np.ndarray, path: str):
    """
    Smooth mesh via marching cubes (requires scikit-image).
    Adds 1-voxel padding to avoid boundary artefacts.
    """
    padded = np.pad(voxels.astype(float), 1, constant_values=0)
    if padded.max() < 0.5:
        open(path, 'w').write("# empty mesh\n")
        return

    verts, faces, normals, _ = marching_cubes(padded, level=0.5)
    verts -= 1   # compensate padding offset

    with open(path, 'w') as f:
        f.write("# 3D Swept Volume  –  marching-cubes mesh\n")
        f.write(f"# vertices={len(verts)}  faces={len(faces)}\n\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        f.write("\n")
        for n in normals:
            f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        f.write("\n")
        for face in faces:
            a, b, c = int(face[0]) + 1, int(face[1]) + 1, int(face[2]) + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")


# Cube geometry (shared between all voxels in fallback export)
_CUBE_V = (np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=float) - 0.5)

_CUBE_F = np.array([
    [0, 2, 1], [0, 3, 2],   # bottom  (-Z)
    [4, 5, 6], [4, 6, 7],   # top     (+Z)
    [0, 1, 5], [0, 5, 4],   # front   (-Y)
    [2, 3, 7], [2, 7, 6],   # back    (+Y)
    [1, 2, 6], [1, 6, 5],   # right   (+X)
    [0, 4, 7], [0, 7, 3],   # left    (-X)
])


def _write_cube_mesh_obj(voxels: np.ndarray, path: str):
    """Fallback: one cube mesh per occupied voxel (no scikit-image needed)."""
    occ = np.argwhere(voxels > 0)
    with open(path, 'w') as f:
        f.write(f"# 3D Swept Volume  –  cube-mesh fallback  occ={len(occ)}\n\n")
        offset = 0
        for idx in occ:
            center = idx.astype(float)
            for v in _CUBE_V + center:
                f.write(f"v {v[0]:.1f} {v[1]:.1f} {v[2]:.1f}\n")
            for face in _CUBE_F:
                a, b, c = face + offset + 1
                f.write(f"f {a} {b} {c}\n")
            offset += 8


# =============================================================================
#  Entry points
# =============================================================================

def quick_test(n: int = 5, out_dir: str = 'quick_test_3d'):
    """
    Generate a small batch, export OBJ files + slice plots for visual inspection.
    Run with:  python ghd_3d.py test
    """
    gen = DynamicScaling3DGenerator(voxel_size=64)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nQuick test: generating {n} samples  →  {out_dir}/\n")
    for i in range(n):
        s   = gen.create_sample('medium')
        pfx = os.path.join(out_dir, f's{i}_{s["shape_name"]}')

        gen.export_obj(s['start_voxel'], f'{pfx}_start.obj')
        gen.export_obj(s['end_voxel'],   f'{pfx}_end.obj')
        gen.export_obj(s['swept_voxel'], f'{pfx}_swept.obj')
        gen._viz_slices(s,               f'{pfx}_slices.png')

        fill = s['swept_voxel'].mean() * 100
        print(f"  [{i}] shape={s['shape_name']:<12}  scale={s['shape_scale']:.2f}×  "
              f"dist={s['distance']:7.1f} mm  sf={s['scale_factor']:.4f}  "
              f"swept_fill={fill:.1f}%")

    print(f"\nDone!  OBJ files + slice plots saved to  {out_dir}/")


def main():
    gen = DynamicScaling3DGenerator(
        voxel_size   = 64,
        target_ratio = 0.6,
        interp_steps = 100,
    )
    gen.generate_dataset(
        n_samples       = 20000,   # 4× more data: 160K effective samples with 8× flip aug
        difficulty_dist = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3},
        save_dir        = 'dataset_3d',
        vis_every       = 100,
        obj_every       = 500,
    )


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        quick_test()
    else:
        main()
