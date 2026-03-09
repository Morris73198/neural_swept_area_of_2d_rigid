"""
RNN 3D Swept Volume Dataset Generator  –  ghd_rnn.py
=====================================================
Extends ghd_3d.py to generate SEQUENCE data for MultiScaleConvGRUNet3D training.

Key difference from ghd_3d.py:
  ⭐ Saves N_KEYFRAMES+1 intermediate voxels (step_voxels) along the path
  ⭐ RNN model can see shape at each keyframe → accumulate swept volume over time
  ⭐ Dataset is named dataset_rnn/ with files rnn_sample_*.npz  (distinct from dataset_3d/)

Dataset format (dataset_rnn/rnn_sample_{i:06d}.npz):
  step_voxels  : [N_KEYFRAMES+1, V, V, V] uint8  –  shape at each keyframe (t=0..N_KEYFRAMES)
  swept_voxel  : [V, V, V]                uint8  –  full swept volume (high-quality GT)
  delta_pose   : [6]                      float32 – (dx,dy,dz)/bbox, (dr,dp,dy)/π
  scale_factor : [1]                      float32 –  voxels/mm
  shape_id     : [1]                      int8    –  0-9 shape type index

step_voxels[0]  = shape at start pose
step_voxels[-1] = shape at end pose
step_voxels[i]  = shape at t = i/N_KEYFRAMES  (SLERP rotation + LERP translation)

The swept_voxel is computed with full high-density interpolation (50-200 steps)
and serves as the training label, regardless of N_KEYFRAMES.

Usage:
  python ghd_rnn.py            # generate 20000 samples → dataset_rnn/
  python ghd_rnn.py test       # quick test (5 samples + slice plots)
  python ghd_rnn.py test 3     # quick test with 3 samples
"""

import sys
import os

# ── Import shared shape/physics code from ghd_3d.py ──────────────────────────
_ED3D_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'edition_3d')
sys.path.insert(0, _ED3D_DIR)

from ghd_3d import (
    Pose3D,
    DynamicScaling3DGenerator,
    HAS_SCIPY,
    HAS_SKIMAGE,
    SHAPE_NAMES,
    _make_shape,
    _write_marching_cubes_obj,
    _write_cube_mesh_obj,
)

try:
    from scipy.spatial.transform import Rotation, Slerp
except ImportError:
    pass

import numpy as np
import json
from typing import Dict
from tqdm import tqdm
import matplotlib.pyplot as plt


# =============================================================================
#  RNN Data Generator
# =============================================================================

class RNNDataGenerator(DynamicScaling3DGenerator):
    """
    3D Swept Volume Dataset Generator for RNN training.

    Inherits all shape/physics logic from DynamicScaling3DGenerator and adds:
      ⭐  _step_voxels():   returns [N_KEYFRAMES+1, V, V, V] voxels at uniform keyframes
      ⭐  create_sample():  overrides parent to include step_voxels
      ⭐  generate_rnn_dataset(): saves rnn_sample_*.npz to dataset_rnn/

    N_KEYFRAMES=8 → 9 voxel snapshots (t = 0, 0.125, 0.25, ... 1.0)
    The model sees the shape moving step-by-step and learns to accumulate swept volume.
    """

    def __init__(self,
                 voxel_size:   int   = 64,
                 target_ratio: float = 0.6,
                 interp_steps: int   = 100,
                 n_keyframes:  int   = 8):
        super().__init__(voxel_size, target_ratio, interp_steps)
        self.n_keyframes = n_keyframes

    # ── sequence voxelisation ─────────────────────────────────────────────────

    def _step_voxels(self,
                     shape,
                     start_pose: Pose3D,
                     end_pose:   Pose3D,
                     world_pts:  np.ndarray) -> np.ndarray:
        """
        ⭐ Core function: generate voxels at N_KEYFRAMES+1 uniformly spaced steps.

        Returns:
          step_voxels : [N_KEYFRAMES+1, V, V, V] uint8
            step_voxels[0]  = start pose voxel
            step_voxels[-1] = end   pose voxel
            step_voxels[i]  = shape at t = i / N_KEYFRAMES
        """
        K = self.n_keyframes
        T = K + 1
        V = self.V

        start_pos = np.array([start_pose.x, start_pose.y, start_pose.z])
        end_pos   = np.array([end_pose.x,   end_pose.y,   end_pose.z])

        if HAS_SCIPY:
            r0    = Rotation.from_euler('ZYX', [start_pose.yaw, start_pose.pitch, start_pose.roll])
            r1    = Rotation.from_euler('ZYX', [end_pose.yaw,   end_pose.pitch,   end_pose.roll])
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        else:
            sa = np.array([start_pose.roll, start_pose.pitch, start_pose.yaw])
            ea = np.array([end_pose.roll,   end_pose.pitch,   end_pose.yaw])
            da = ea - sa
            for k in range(3):
                da[k] = np.arctan2(np.sin(da[k]), np.cos(da[k]))

        step_voxels = np.zeros((T, V, V, V), dtype=np.uint8)

        for i in range(T):
            t     = i / K
            pos_t = (1.0 - t) * start_pos + t * end_pos

            if HAS_SCIPY:
                R_t = slerp(t).as_matrix()
            else:
                angles_t = sa + t * da
                p = Pose3D(*pos_t, angles_t[0], angles_t[1], angles_t[2])
                R_t = p.get_R()

            local_pts = (R_t.T @ (world_pts - pos_t).T).T
            step_voxels[i] = shape.is_inside(local_pts).reshape(V, V, V).astype(np.uint8)

        return step_voxels   # [T, V, V, V]

    # ── sample creation ───────────────────────────────────────────────────────

    def create_rnn_sample(self, difficulty: str = 'medium') -> Dict:
        """
        ⭐ Core function: create one labelled RNN sample.

        Returns dict:
          step_voxels  : [N_KEYFRAMES+1, V, V, V] uint8  – shape at each keyframe
          swept_voxel  : [V, V, V]                uint8  – full swept volume (GT)
          delta_pose   : [6]                      float32
          scale_factor : float
          + metadata: shape_name, shape_scale, distance, bbox_size
        """
        scale_ranges = {'easy': (0.8, 1.5), 'medium': (0.3, 3.0), 'hard': (0.05, 10.0)}
        dist_ranges  = {'easy': (10, 200),   'medium': (50, 500),   'hard': (10, 3000)}

        scale_range = scale_ranges[difficulty]
        dist_range  = dist_ranges[difficulty]

        # ── sample shape ──────────────────────────────────────────────────────
        shape_id = int(np.random.randint(0, len(SHAPE_NAMES)))
        scale    = float(np.random.uniform(*scale_range))
        shape    = _make_shape(shape_id, scale)

        # ── sample start pose ─────────────────────────────────────────────────
        x0, y0, z0 = np.random.uniform(100, 900, 3)
        roll0  = np.random.uniform(0,          2 * np.pi)
        pitch0 = np.random.uniform(-np.pi / 2, np.pi / 2)
        yaw0   = np.random.uniform(0,          2 * np.pi)
        start_pose = Pose3D(x0, y0, z0, roll0, pitch0, yaw0)

        # ── sample end pose ───────────────────────────────────────────────────
        dist  = float(np.random.uniform(*dist_range))
        phi   = np.random.uniform(0, 2 * np.pi)
        theta = float(np.arccos(np.clip(1.0 - 2.0 * np.random.random(), -1.0, 1.0)))

        dx = dist * np.sin(theta) * np.cos(phi)
        dy = dist * np.sin(theta) * np.sin(phi)
        dz = dist * np.cos(theta)

        end_pose = Pose3D(
            x=x0 + dx,  y=y0 + dy,  z=z0 + dz,
            roll  = roll0  + np.random.uniform(-np.pi,     np.pi),
            pitch = pitch0 + np.random.uniform(-np.pi / 2, np.pi / 2),
            yaw   = yaw0   + np.random.uniform(-np.pi,     np.pi),
        )

        # ── combined bounding box + dynamic scale ─────────────────────────────
        verts_s = start_pose.transform_pts(shape.corner_verts())
        verts_e = end_pose.transform_pts(shape.corner_verts())
        bbox_center, bbox_size = self._combined_bbox(verts_s, verts_e)
        sf = self._scale_factor(bbox_size)

        wpts = self._world_pts(bbox_center, sf)   # [V³, 3]

        # ── high-quality swept volume (full path interpolation) ───────────────
        n_steps    = max(50, min(200, int(dist / 5)))
        swept_vox  = self._swept_volume(shape, start_pose, end_pose, wpts, n_steps)

        # ── keyframe sequence voxels ──────────────────────────────────────────
        step_vox   = self._step_voxels(shape, start_pose, end_pose, wpts)

        # ── normalised 6-DOF motion vector ────────────────────────────────────
        dp = end_pose.to_array() - start_pose.to_array()
        for k in range(3, 6):
            dp[k] = np.arctan2(np.sin(dp[k]), np.cos(dp[k]))

        delta_pose = np.array([
            dp[0] / bbox_size, dp[1] / bbox_size, dp[2] / bbox_size,
            dp[3] / np.pi,     dp[4] / np.pi,     dp[5] / np.pi,
        ], dtype=np.float32)

        return dict(
            step_voxels  = step_vox,
            swept_voxel  = swept_vox,
            delta_pose   = delta_pose,
            scale_factor = np.float32(sf),
            shape_id     = shape_id,
            # metadata
            shape_name   = SHAPE_NAMES[shape_id],
            shape_scale  = scale,
            distance     = dist,
            bbox_size    = bbox_size,
        )

    # ── dataset generation ────────────────────────────────────────────────────

    def generate_rnn_dataset(self,
                             n_samples:       int  = 20000,
                             difficulty_dist: Dict = None,
                             save_dir:        str  = 'dataset_rnn',
                             vis_every:       int  = 200):
        """Generate and save the full RNN dataset to dataset_rnn/."""

        if difficulty_dist is None:
            difficulty_dist = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3}

        os.makedirs(save_dir, exist_ok=True)

        print(f"\n{'=' * 64}")
        print("RNN 3D Swept Volume Dataset  –  ghd_rnn.py")
        print(f"{'=' * 64}")
        print(f"  Samples      : {n_samples}")
        print(f"  Voxel grid   : {self.V}³")
        print(f"  Keyframes    : {self.n_keyframes}  (step_voxels shape: [{self.n_keyframes+1}, {self.V}, {self.V}, {self.V}])")
        print(f"  Shapes       : {SHAPE_NAMES}")
        print(f"  Difficulty   : {difficulty_dist}")
        print(f"  Save to      : {save_dir}/rnn_sample_*.npz")
        print(f"{'=' * 64}\n")

        stats: Dict = dict(distances=[], bbox_sizes=[], sfs=[], shape_cnt={})

        for i in tqdm(range(n_samples), desc="Generating RNN samples"):
            diff = np.random.choice(list(difficulty_dist.keys()),
                                    p=list(difficulty_dist.values()))
            s = self.create_rnn_sample(diff)

            np.savez_compressed(
                os.path.join(save_dir, f'rnn_sample_{i:06d}.npz'),
                step_voxels  = s['step_voxels'],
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
                self._viz_rnn_slices(s, os.path.join(save_dir, f'rnn_vis_{i:06d}.png'))

        # ── stats ──────────────────────────────────────────────────────────────
        dist_arr = np.array(stats['distances'])
        bbox_arr = np.array(stats['bbox_sizes'])
        sf_arr   = np.array(stats['sfs'])

        stats_out = dict(
            n_samples          = n_samples,
            voxel_size         = self.V,
            n_keyframes        = self.n_keyframes,
            shape_distribution = stats['shape_cnt'],
            distance  = dict(min=float(dist_arr.min()), max=float(dist_arr.max()),
                             mean=float(dist_arr.mean())),
            bbox_size = dict(min=float(bbox_arr.min()), max=float(bbox_arr.max()),
                             mean=float(bbox_arr.mean())),
            scale_factor = dict(min=float(sf_arr.min()), max=float(sf_arr.max()),
                                mean=float(sf_arr.mean())),
        )

        with open(os.path.join(save_dir, 'rnn_stats.json'), 'w') as f:
            json.dump(stats_out, f, indent=2)

        print(f"\n{'=' * 64}")
        print("RNN dataset generation complete!")
        print(f"  Shape distribution : {stats['shape_cnt']}")
        print(f"  Keyframes per sample : {self.n_keyframes + 1}")
        print(f"  Files in {save_dir}/")
        print(f"{'=' * 64}\n")

    # ── visualisation ─────────────────────────────────────────────────────────

    def _viz_rnn_slices(self, s: Dict, path: str):
        """Visualise: first keyframe, middle keyframe, last keyframe, swept volume."""
        mid_frame = self.n_keyframes // 2
        mid_vox   = self.V // 2

        step_vox  = s['step_voxels']   # [T, V, V, V]
        swept_vox = s['swept_voxel']   # [V, V, V]

        items = [
            (step_vox[0],         'Start (t=0)',    'Blues'),
            (step_vox[mid_frame], f'Mid  (t={mid_frame}/{self.n_keyframes})', 'Purples'),
            (step_vox[-1],        'End  (t=1)',      'Greens'),
            (swept_vox,           'Swept (GT)',       'Reds'),
        ]

        fig, axes = plt.subplots(4, 3, figsize=(12, 16))
        for row, (v, title, cm) in enumerate(items):
            axes[row, 0].imshow(v[mid_vox, :, :], cmap=cm, origin='lower')
            axes[row, 0].set_title(f'{title}  XY-slice')
            axes[row, 1].imshow(v[:, mid_vox, :], cmap=cm, origin='lower')
            axes[row, 1].set_title(f'{title}  XZ-slice')
            axes[row, 2].imshow(v[:, :, mid_vox], cmap=cm, origin='lower')
            axes[row, 2].set_title(f'{title}  YZ-slice')
            for ax in axes[row]:
                ax.axis('off')

        plt.suptitle(
            f"shape={s['shape_name']}  scale={s['shape_scale']:.2f}×  "
            f"dist={s['distance']:.0f} mm  keyframes={self.n_keyframes+1}  "
            f"swept_fill={swept_vox.mean() * 100:.1f}%",
            fontsize=9)
        plt.tight_layout()
        plt.savefig(path, dpi=80, bbox_inches='tight')
        plt.close()


# =============================================================================
#  Entry points
# =============================================================================

def quick_test(n: int = 5, out_dir: str = 'quick_test_rnn'):
    """Generate a small batch for visual inspection.  python ghd_rnn.py test"""
    gen = RNNDataGenerator(voxel_size=64, n_keyframes=8)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nRNN quick test: generating {n} samples → {out_dir}/\n")
    for i in range(n):
        s   = gen.create_rnn_sample('medium')
        pfx = os.path.join(out_dir, f's{i}_{s["shape_name"]}')

        gen._viz_rnn_slices(s, f'{pfx}_rnn_slices.png')

        # Export start, end, swept as OBJ
        if HAS_SKIMAGE:
            _write_marching_cubes_obj(s['step_voxels'][0],  f'{pfx}_start.obj')
            _write_marching_cubes_obj(s['step_voxels'][-1], f'{pfx}_end.obj')
            _write_marching_cubes_obj(s['swept_voxel'],     f'{pfx}_swept.obj')
        else:
            _write_cube_mesh_obj(s['step_voxels'][0],  f'{pfx}_start.obj')
            _write_cube_mesh_obj(s['step_voxels'][-1], f'{pfx}_end.obj')
            _write_cube_mesh_obj(s['swept_voxel'],     f'{pfx}_swept.obj')

        T    = s['step_voxels'].shape[0]
        fill = s['swept_voxel'].mean() * 100
        print(f"  [{i}] shape={s['shape_name']:<12}  scale={s['shape_scale']:.2f}×  "
              f"dist={s['distance']:7.1f} mm  keyframes={T}  swept_fill={fill:.1f}%")

    print(f"\nDone!  Slice plots + OBJ files saved to {out_dir}/")


def main():
    gen = RNNDataGenerator(
        voxel_size   = 64,
        target_ratio = 0.6,
        interp_steps = 100,
        n_keyframes  = 8,
    )
    gen.generate_rnn_dataset(
        n_samples       = 20000,
        difficulty_dist = {'easy': 0.2, 'medium': 0.5, 'hard': 0.3},
        save_dir        = 'dataset_rnn',
        vis_every       = 200,
    )


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        quick_test(n)
    else:
        main()
