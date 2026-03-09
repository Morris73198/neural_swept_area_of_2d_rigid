"""
3D Swept Volume Network – Training Script  (train_3d.py)
=========================================================
Architecture: 3D Residual U-Net with Dual Motion Fusion + FiLM Conditioning
             + Attention Gates + Deep Supervision + Boundary-weighted Loss

Key upgrades vs plain ResUNet3D (to push IoU 0.76 → ~0.90):

  ⭐ Residual prediction:
       swept_volume ⊇ union(start, end) always by definition.
       Model predicts ONLY the extra swept region beyond union.
       At inference: pred_full = max(pred_residual, union)
       → guarantees zero FN for start/end positions; simplifies learning task.

  ⭐ FiLM decoder conditioning (dual fusion):
       Early broadcast fusion (Ed7 style) kept for encoder spatial context.
       FiLM: MotionEncoder MLP → (γ, β) for bottleneck + each decoder level.
       (1+γ)·features + β  (identity-residual, zero-initialized for stability)
       → decoder has direct, scale-aware motion conditioning at every resolution.

  ⭐ Attention Gates on skip connections (NEW):
       Soft 3D attention gate on each encoder→decoder skip connection.
       Gate signal from coarser decoder output focuses the skip features
       on spatially relevant (boundary) regions.
       att = σ(W_g(g↑) + W_x(x) + b)  →  out = x · att
       → significantly improves boundary / edge-detail prediction.

  ⭐ Deep Supervision at dec3 + dec2 (NEW):
       Auxiliary output heads at 1/4 and 1/2 resolution decoder stages.
       Loss = main_loss + 0.3·aux_dec3_loss + 0.1·aux_dec2_loss
       → forces intermediate features to carry fine-grained detail;
          stronger gradient signal reaches early encoder layers.

  ⭐ Boundary-weighted Loss (NEW):
       Surface voxels of GT swept volume identified via morphological
       dilation − erosion (max_pool3d trick, no extra params).
       Loss weight = 1 + boundary_w · boundary_mask at each voxel.
       → directly penalises errors at the swept-volume surface.

  ⭐ Focal + Dice loss (replaces BCE + Dice):
       Focal down-weights easy interior voxels; focuses on hard boundaries.
       Combined with Dice for class-imbalance handling in sparse 3D residuals.

Input pipeline:
  start_voxel + end_voxel  →  [B, 2, V, V, V]
  delta_pose (6DOF)         →  [B, 6]  broadcast  →  [B, 6, V, V, V]
  concat                    →  [B, 8, V, V, V]  into encoder

Encoder / Decoder channels (default base_ch=32):
  enc1:  8   → 32    [V   = 64]
  enc2:  32  → 64    [V/2 = 32]
  enc3:  64  → 128   [V/4 = 16]
  enc4:  128 → 256   [V/8 = 8 ]
  bottleneck: 512    [V/16= 4 ]
  For base_ch=48: use --base_ch 48 (larger, better for complex motions)

Loss: α·Focal(γ=2) + (1−α)·Dice + boundary_w·BoundaryLoss
Metric: 3D volumetric IoU  (computed on FULL swept = max(pred_residual, union))
LR schedule: ReduceLROnPlateau (patience=5, factor=0.5, monitor val_iou)
Checkpointing: best model saved whenever val_iou improves

Usage:
  python train_3d.py                              # default settings
  python train_3d.py --data dataset_3d            # specify dataset path
  python train_3d.py --base_ch 48 --epochs 200    # recommended for IoU ~0.90
  python train_3d.py --voxel_size 32              # lighter (32³ voxels)
  python train_3d.py --batch_size 4               # increase if GPU allows
  python train_3d.py --resume runs_3d/best_model.pth  # resume (partial load OK)
  python train_3d.py --no_deep_sup --boundary_w 0  # disable new features
"""

import argparse
import os
import json
import numpy as np
from tqdm import tqdm
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# =============================================================================
#  ⭐ Direction-3: EMA (Exponential Moving Average) Model
# =============================================================================

class ModelEMA:
    """Exponential Moving Average of model weights.

    shadow ← d · shadow + (1−d) · θ   (after each optimizer.step())

    Why this breaks the 80% plateau
    --------------------------------
    Val IoU fluctuates ±2 pp each epoch because the instantaneous training
    weights are noisy.  The EMA shadow is a weighted average over the last
    ~1/(1−d) steps, yielding much smoother predictions.  The EMA model
    consistently out-performs the raw model by 1–3 pp IoU at convergence
    (used in EfficientDet, YOLO v8, nnU-Net, etc.).

    Warmup-corrected effective decay
    ---------------------------------
    effective_d = min(decay, (1+step)/(10+step))
    At step 1  → d≈0.18  (very responsive, ignores noisy initialisation)
    At step 100→ d≈0.907
    At step 10k→ d≈0.9999 (full smoothing)
    → EMA is useful from step 1, not just after thousands of steps.

    Args:
        model : the training model whose weights are tracked
        decay : target EMA decay (default 0.9999 ≈ 10k-step window)
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay  = decay
        self.step   = 0
        # Store shadow as float32 regardless of model dtype (amp safety)
        self.shadow = {k: v.clone().detach().float()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Call once per optimizer step, after optimizer.step()."""
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))  # warmup
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_((1.0 - d) * v.float())
            else:
                self.shadow[k].copy_(v)  # integer buffers (e.g. num_batches_tracked)

    @contextmanager
    def context(self, model: nn.Module):
        """Context manager: temporarily swap model weights ↔ EMA shadow.

        Usage::
            with ema.context(model):
                val_loss, val_iou = validate(model, ...)
        Model weights are fully restored on exit (even on exception).
        """
        original = {k: v.clone() for k, v in model.state_dict().items()}
        ema_state = {k: v.to(original[k].dtype) for k, v in self.shadow.items()}
        model.load_state_dict(ema_state)
        try:
            yield
        finally:
            model.load_state_dict(original)

    def state_dict(self) -> dict:
        return {'decay': self.decay, 'step': self.step, 'shadow': self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.decay  = state['decay']
        self.step   = state['step']
        self.shadow = state['shadow']


# =============================================================================
#  Dataset
# =============================================================================

class SweptVolumeDataset3D(Dataset):
    """
    Loads 3D swept-volume NPZ samples generated by ghd_3d.py.

    Each sample provides:
      start_voxel  : [V, V, V] uint8
      end_voxel    : [V, V, V] uint8
      swept_voxel  : [V, V, V] uint8   ← full swept volume (used to derive residual)
      delta_pose   : [6]       float32  (dx,dy,dz)/bbox, (droll,dpitch,dyaw)/π

    ⭐  Residual prediction strategy:
      swept_volume ⊇ union(start, end) always by definition.
      We predict only the extra intermediate-swept voxels beyond what start+end cover.
        union    = max(start_voxel, end_voxel)           ← free, always correct
        residual = clip(swept_voxel − union, 0, 1)       ← model prediction target
      At inference: pred_full = max(pred_residual, union)
      This guarantees zero false-negatives for start/end positions.

    __getitem__ returns:
      'voxels' : [2, V, V, V] float32  – stacked start + end
      'motion' : [6]          float32  – 6DOF normalised delta pose
      'target' : [1, V, V, V] float32  – RESIDUAL swept target (beyond union)
      'union'  : [1, V, V, V] float32  – union(start, end), for IoU reconstruction

    Voxel axis convention (from ghd_3d.py meshgrid indexing='ij'):
      axis 0 = Z,  axis 1 = Y,  axis 2 = X

    Flip symmetry for ZYX Euler angles (derived from reflection conjugation):
      Flip X (axis 2): dx→-dx,            dpitch→-dpitch, dyaw→-dyaw
      Flip Y (axis 1): dy→-dy, droll→-droll,              dyaw→-dyaw
      Flip Z (axis 0): dz→-dz, droll→-droll, dpitch→-dpitch
    """

    def __init__(self, data_dir: str, augment: bool = False):
        self.data_dir = data_dir
        self.augment  = augment
        self.files = sorted(
            f for f in os.listdir(data_dir)
            if f.startswith('sample_') and f.endswith('.npz')
        )
        if not self.files:
            raise FileNotFoundError(f"No sample_*.npz files found in {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(os.path.join(self.data_dir, self.files[idx]))

        start_v = data['start_voxel'].astype(np.float32)   # [V, V, V]
        end_v   = data['end_voxel'].astype(np.float32)     # [V, V, V]
        target  = data['swept_voxel'].astype(np.float32)   # [V, V, V]
        motion  = data['delta_pose'].astype(np.float32).copy()  # [6]

        if self.augment:
            # Flip X (voxel axis 2): dx→-dx, dpitch→-dpitch, dyaw→-dyaw
            if np.random.random() > 0.5:
                start_v = start_v[:, :, ::-1].copy()
                end_v   = end_v  [:, :, ::-1].copy()
                target  = target [:, :, ::-1].copy()
                motion[0] *= -1   # dx
                motion[4] *= -1   # dpitch
                motion[5] *= -1   # dyaw

            # Flip Y (voxel axis 1): dy→-dy, droll→-droll, dyaw→-dyaw
            if np.random.random() > 0.5:
                start_v = start_v[:, ::-1, :].copy()
                end_v   = end_v  [:, ::-1, :].copy()
                target  = target [:, ::-1, :].copy()
                motion[1] *= -1   # dy
                motion[3] *= -1   # droll
                motion[5] *= -1   # dyaw

            # Flip Z (voxel axis 0): dz→-dz, droll→-droll, dpitch→-dpitch
            if np.random.random() > 0.5:
                start_v = start_v[::-1, :, :].copy()
                end_v   = end_v  [::-1, :, :].copy()
                target  = target [::-1, :, :].copy()
                motion[2] *= -1   # dz
                motion[3] *= -1   # droll
                motion[4] *= -1   # dpitch

        # Inputs: [2, V, V, V]
        voxels = torch.from_numpy(np.stack([start_v, end_v], axis=0))

        # Motion: [6]
        motion = torch.from_numpy(motion)

        # ⭐  Residual prediction: target = swept − union(start, end)
        union_v  = np.maximum(start_v, end_v)                    # [V,V,V]
        residual = np.clip(target - union_v, 0.0, 1.0)           # [V,V,V]

        return {
            'voxels': voxels,
            'motion': motion,
            'target': torch.from_numpy(residual[None]),           # [1,V,V,V] residual
            'union':  torch.from_numpy(union_v[None]),            # [1,V,V,V] union
        }


# =============================================================================
#  3D Residual U-Net  (ResUNet3D – Ed7 style with residual blocks + FiLM)
# =============================================================================

class ResBlock3D(nn.Module):
    """
    Residual double-conv block with InstanceNorm.

    Structure:
        x → Conv-IN-ReLU → [Dropout] → Conv-IN → + skip → ReLU → out
                                                    ↑
                                               1×1×1 proj (if in_ch ≠ out_ch)
                                               else Identity

    Using residual connections instead of plain double-conv because:
      • Better gradient flow → deeper features learnable
      • Skip path lets the block learn residuals (easier optimisation)
      • 1×1 projection handles channel changes without extra parameters

    dropout=0.0  → encoder (no regularisation needed, features still raw)
    dropout=0.05 → decoder & bottleneck (mild regularisation)
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
        )
        self.skip = (nn.Conv3d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.body(x) + self.skip(x))


class AttentionGate3D(nn.Module):
    """
    ⭐ Soft 3D Attention Gate for skip connections.

    Focuses skip-connection features on spatially relevant (boundary) regions
    by gating them with a signal from the coarser decoder output.

    Mechanism:
        g  : gate signal from decoder  [B, F_g, g_d, g_h, g_w]  (coarse, semantic)
        x  : skip signal from encoder  [B, F_l, x_d, x_h, x_w]  (fine, spatial)

        g_up = upsample(g) to match x resolution
        att  = σ( W_g(g_up) + W_x(x) + b )        [B, 1, x_d, x_h, x_w]
        out  = x * att                              attended skip features

    Benefits:
      • Suppresses irrelevant background features in skip connections
      • Focuses decoder on boundary/edge regions where IoU errors occur
      • Negligible parameter overhead (two 1×1×1 convolutions + 1 output)
      • Zero-cost at inference: same computation as standard skip concat

    Args:
        F_g   : channels in gate signal (decoder output channels)
        F_l   : channels in skip signal (encoder output channels)
        F_int : intermediate channels (typically F_l // 2)
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Conv3d(F_g, F_int, kernel_size=1, bias=True)
        self.W_x = nn.Conv3d(F_l, F_int, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

        # Zero-init psi to start as pass-through gate (all attention = 0.5 → sigmoid(0)=0.5)
        nn.init.zeros_(self.psi[0].weight)
        nn.init.zeros_(self.psi[0].bias)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g : gate signal  [B, F_g, ...]  – from coarser decoder level
            x : skip signal  [B, F_l, ...]  – from encoder skip connection
        Returns:
            attended skip features  [B, F_l, ...]
        """
        g_up = F.interpolate(g, size=x.shape[2:], mode='trilinear', align_corners=True)
        att = self.psi(self.relu(self.W_g(g_up) + self.W_x(x)))  # [B,1,d,h,w]
        return x * att


class Up3D(nn.Module):
    """
    ⭐ Learnable 3D upsampling via ConvTranspose3d (replaces trilinear).

    Standard trilinear interpolation is a fixed smooth kernel — it cannot
    learn to reconstruct sharp edges or thin swept-volume boundaries.
    ConvTranspose3d (transposed convolution) is a learned upsampling:
    the kernel weights adapt during training to best recover fine spatial
    detail from the compressed decoder features.

    Structure:
        ConvTranspose3d(in_ch, in_ch, kernel=2, stride=2)
        → doubles spatial resolution along each axis
        → if output size ≠ ref size (non-power-of-2 inputs), fall back to
          a single trilinear resize to match exactly

    Args:
        in_ch : number of input (= output) channels
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = nn.ConvTranspose3d(in_ch, in_ch, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:],
                              mode='trilinear', align_corners=True)
        return x


class ASPP3D(nn.Module):
    """
    ⭐ 3D Atrous Spatial Pyramid Pooling at the enc3 level (V/4 resolution).

    The boundary of a swept volume is a multi-scale structure:
    thin surface shells require fine-grained context (small RF),
    while predicting WHERE the shell is requires coarse motion context (large RF).
    ASPP captures both simultaneously with parallel dilated convolutions.

    Structure (in_ch → in_ch):
        Branch r=1 : 3×3×3 conv,         RF = 3  voxels  (local surface normal)
        Branch r=2 : 3×3×3 dilated d=2,  RF = 5  voxels  (surface neighbourhood)
        Branch r=4 : 3×3×3 dilated d=4,  RF = 9  voxels  (structural context)
        Global avg : AdaptiveAvgPool3d(1)          (whole-volume context)
        → concat 4 × mid_ch → project back to in_ch → residual add to input

    Applied at enc3 (V/4 = 16³ for default V=64):
      All dilation rates are spatially valid at 16³ resolution.
      The enhanced features are used both as the skip connection for dec3
      and as input to enc4 (so the bottleneck also benefits).

    Args:
        in_ch : number of channels (input and output), default b*4
        rates : dilation rates for the parallel branches
    """

    def __init__(self, in_ch: int, rates: tuple = (1, 2, 4)):
        super().__init__()
        mid = max(in_ch // 4, 16)   # per-branch channels
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_ch, mid, 3, padding=r, dilation=r, bias=False),
                nn.InstanceNorm3d(mid, affine=True),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_ch, mid, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        n_branches = len(rates) + 1   # parallel + global
        self.project = nn.Sequential(
            nn.Conv3d(mid * n_branches, in_ch, 1, bias=False),
            nn.InstanceNorm3d(in_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [b(x) for b in self.branches]
        gap   = self.gap_branch(x).expand_as(feats[0])
        out   = self.project(torch.cat(feats + [gap], dim=1))
        return out + x   # residual: ASPP enriches features without disrupting flow


class HRDetailPath(nn.Module):
    """
    ⭐ High-Resolution Detail Path – parallel branch that never loses fine detail.

    The main U-Net path compresses spatial information through 4 levels of
    max-pooling, irreversibly losing high-frequency boundary information.
    This lightweight parallel branch operates at 3 scales (V, V/2, V/4)
    with small receptive-field convolutions, preserving full-resolution
    edge features throughout.

    The branch features are injected into the decoder via zero-initialized
    1×1×1 projections (residual addition), so:
      • At initialisation: zero contribution → training starts identically
        to the base U-Net (stable).
      • As training progresses: the projections learn to add boundary-
        sharpening residuals that the compressed decoder path cannot provide.

    Injection points:
        hr1 [B, hr_ch, V,   V,   V  ] → add to d1 (full-resolution decoder output)
        hr2 [B, hr_ch, V/2, V/2, V/2] → add to d2
        hr3 [B, hr_ch, V/4, V/4, V/4] → add to d3

    Args:
        in_ch  : input channels (= first_ch = 8 for default settings)
        hr_ch  : output channels per scale (= base_ch // 2 = 16 by default)
    """

    def __init__(self, in_ch: int, hr_ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(2, 2)
        # Scale 1: V  (full resolution)
        self.s1 = nn.Sequential(
            nn.Conv3d(in_ch, hr_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hr_ch, affine=True),
            nn.ReLU(inplace=True),
        )
        # Scale 2: V/2
        self.s2 = nn.Sequential(
            nn.Conv3d(hr_ch, hr_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hr_ch, affine=True),
            nn.ReLU(inplace=True),
        )
        # Scale 3: V/4
        self.s3 = nn.Sequential(
            nn.Conv3d(hr_ch, hr_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hr_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        """
        Returns (hr1, hr2, hr3) feature maps at V, V/2, V/4 resolutions.
        """
        f1 = self.s1(x)               # [B, hr_ch, V,   V,   V  ]
        f2 = self.s2(self.pool(f1))   # [B, hr_ch, V/2, V/2, V/2]
        f3 = self.s3(self.pool(f2))   # [B, hr_ch, V/4, V/4, V/4]
        return f1, f2, f3


class MotionEncoder(nn.Module):
    """
    6DOF motion → FiLM (γ, β) conditioning parameters for 5 decoder scales.

    FiLM (Feature-wise Linear Modulation): out = γ · features + β
    Applied to: bottleneck output, then each of the 4 decoder outputs.
    This gives the decoder a direct, scale-aware path to motion information,
    complementing the early broadcast fusion in the encoder.

    Args:
        motion_dim : input dimension (default 6 for 6DOF)
        base_ch    : U-Net base channels (must match UNet3D.base_ch)
    """

    def __init__(self, motion_dim: int = 6, base_ch: int = 32):
        super().__init__()
        b, hidden = base_ch, 128
        self.mlp = nn.Sequential(
            nn.Linear(motion_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),     nn.SiLU(),
        )
        # One (γ, β) head per decoder level: bn + dec4 + dec3 + dec2 + dec1
        chs = [b * 16, b * 8, b * 4, b * 2, b]
        self.heads = nn.ModuleList([nn.Linear(hidden, 2 * c) for c in chs])

    def forward(self, motion: torch.Tensor):
        """Returns list of 5 (gamma, beta) pairs, one per decoder scale."""
        h = self.mlp(motion)
        out = []
        for head in self.heads:
            gb = head(h)                          # [B, 2*c]
            gamma, beta = gb.chunk(2, dim=-1)     # each [B, c]
            out.append((gamma, beta))
        return out                                # 5 × (gamma [B,c], beta [B,c])

    def _zero_init_heads(self):
        """Zero-initialize all FiLM heads so they start as identity transform.

        With zero weights: gamma=0 → scale = (1+gamma) = 1, beta=0 → shift = 0.
        Film output = 1·x + 0 = x  (identity).
        This ensures the network starts identically to plain ResUNet3D,
        and only learns to deviate from identity where motion-specific
        gating helps. Same technique used in diffusion model FiLM conditioning.
        """
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)


def film_apply(x: torch.Tensor,
               gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Apply identity-residual FiLM: (1 + γ)·x + β.

    With zero-initialized FiLM heads: gamma=0, beta=0
    → (1+0)·x + 0 = x  (identity at initialization, stable training start).
    """
    return (1.0 + gamma[:, :, None, None, None]) * x + beta[:, :, None, None, None]


class BoundaryDecoder(nn.Module):
    """Lightweight boundary detection head sharing decoder features d2 and d1.

    Design
    ------
    Input : d2 [B, ch_d2, V/2, …]  and  d1 [B, ch_d1, V, …]
    Steps :
      1. Upsample d2 to V, concatenate with d1  →  [B, ch_d2+ch_d1, V, …]
      2. Two 3×3×3 Conv-IN-GELU layers → boundary feature map  (mid channels)
      3. pred_head  : 1×1 conv → sigmoid  → boundary probability [B,1,V,V,V]
      4. gate_proj  : 1×1 conv → sigmoid  → spatial gate        [B,ch_d1,V,V,V]

    Usage in UNet3D.forward()
    -------------------------
      bnd_pred, bnd_gate = self.bnd_decoder(d2, d1)
      d1_gated = d1 * (1.0 + bnd_gate)   # amplify boundary-region features
      pred = sigmoid(out_conv(d1_gated))  # main head sees sharpened boundary

    gate_proj is zero-initialised → identity at epoch-0 (d1_gated = d1·1 = d1).
    The boundary branch activates gradually, safely decoupled from early training.
    """
    def __init__(self, ch_d2: int, ch_d1: int):
        super().__init__()
        mid = ch_d1
        self.refine = nn.Sequential(
            nn.Conv3d(ch_d2 + ch_d1, mid, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid),
            nn.GELU(),
            nn.Conv3d(mid, mid, 3, padding=1, bias=False),
            nn.InstanceNorm3d(mid),
            nn.GELU(),
        )
        # gate: bias=-10 → sigmoid(-10)≈0.000045 → d1_gated≈d1 at init (true identity)
        # weight=0 so gate=σ(bias) regardless of features; gradient flows to bias first.
        self.gate_proj = nn.Conv3d(mid, ch_d1, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -10.0)   # sigmoid(-10)≈0 → identity
        # boundary prediction head
        self.pred_head = nn.Conv3d(mid, 1, 1)

    def forward(self, d2: torch.Tensor, d1: torch.Tensor):
        d2_up = F.interpolate(d2, size=d1.shape[2:],
                              mode='trilinear', align_corners=False)
        feat     = self.refine(torch.cat([d2_up, d1], dim=1))
        gate     = torch.sigmoid(self.gate_proj(feat))        # [B,ch_d1,V,V,V]
        bnd_pred = torch.sigmoid(self.pred_head(feat))        # [B,1,    V,V,V]
        return bnd_pred, gate


class UNet3D(nn.Module):
    """
    3D Residual U-Net with Dual Motion Fusion + FiLM + Attention Gates
    + optional Deep Supervision heads.

    ⭐  Early motion fusion (Ed7 style):
        motion [B, 6] → broadcast → [B, 6, V, V, V]
        concat with voxels [B, 2, V, V, V] → [B, 8, V, V, V]
        → gives encoder spatial awareness of motion direction

    ⭐  FiLM decoder conditioning:
        MotionEncoder MLP: motion [B, 6] → 5 × (γ [B,c], β [B,c])
        Applied after bottleneck and each decoder output:
          features → (1+γ) · features + β

    ⭐  Attention Gates (NEW):
        Each skip connection is gated by the coarser decoder signal.
        att = σ(W_g(g_up) + W_x(x) + b)  →  skip = x * att
        → focuses decoder on boundary/edge regions.

    ⭐  Deep Supervision (NEW, optional via deep_sup=True):
        Auxiliary 1×1×1 conv heads at dec3 (V/4) and dec2 (V/2).
        Used only during training; forward returns (pred, aux3, aux2).
        → forces intermediate layers to carry fine-grained spatial detail.

    ⭐  Residual blocks (ResUNet-style):
        1×1×1 shortcut path in every enc/dec/bottleneck block

    Args:
        in_ch     : visual input channels (default 2: start + end voxel)
        base_ch   : first encoder output channels (default 32)
        motion_dim: motion vector dimension (default 6 for 6DOF)
        deep_sup  : enable deep supervision aux heads (default True)
    """

    def __init__(self, in_ch: int = 2, base_ch: int = 32,
                 motion_dim: int = 6, deep_sup: bool = True):
        super().__init__()
        b = base_ch
        self.motion_dim = motion_dim
        self.deep_sup   = deep_sup
        first_ch = in_ch + motion_dim   # 2 + 6 = 8

        # ── Encoder (no dropout – raw feature extraction) ─────────────────────
        self.enc1 = ResBlock3D(first_ch, b)          # [V]      8  → b
        self.enc2 = ResBlock3D(b,        b * 2)      # [V/2]    b  → b*2
        self.enc3 = ResBlock3D(b * 2,    b * 4)      # [V/4]    b*2→ b*4
        self.enc4 = ResBlock3D(b * 4,    b * 8)      # [V/8]    b*4→ b*8
        self.pool = nn.MaxPool3d(2, 2)

        # ── Bottleneck (mild dropout 0.05) ────────────────────────────────────
        self.bottleneck = ResBlock3D(b * 8, b * 16, dropout=0.05)
        #                                             # [V/16]  b*8 → b*16

        # ── FiLM motion conditioning for decoder ──────────────────────────────
        self.motion_enc = MotionEncoder(motion_dim, base_ch)
        self.motion_enc._zero_init_heads()

        # ── ⭐ ASPP: multi-scale context at enc3 (V/4 resolution) ────────────
        self.aspp = ASPP3D(b * 4, rates=(1, 2, 4))

        # ── ⭐ High-Resolution Detail Path (parallel, never downsamples >2×) ──
        hr_ch = max(b // 2, 8)
        self.hr_ch = hr_ch
        self.hr = HRDetailPath(first_ch, hr_ch)
        # Zero-init projections: HR features injected as residuals into dec3/2/1
        # Zero-init → identity at start → stable; learns boundary detail over time
        def _zero_proj(in_c, out_c):
            m = nn.Conv3d(in_c, out_c, 1, bias=True)
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
            return m
        self.hr_proj3 = _zero_proj(hr_ch, b * 4)   # inject at d3
        self.hr_proj2 = _zero_proj(hr_ch, b * 2)   # inject at d2
        self.hr_proj1 = _zero_proj(hr_ch, b)        # inject at d1

        # ── ⭐ Attention Gates on skip connections ─────────────────────────────
        self.att4 = AttentionGate3D(F_g=b * 16, F_l=b * 8, F_int=b * 4)
        self.att3 = AttentionGate3D(F_g=b * 8,  F_l=b * 4, F_int=b * 2)
        self.att2 = AttentionGate3D(F_g=b * 4,  F_l=b * 2, F_int=b)
        self.att1 = AttentionGate3D(F_g=b * 2,  F_l=b,     F_int=max(b // 2, 1))

        # ── ⭐ Learnable upsampling (ConvTranspose3d) ─────────────────────────
        self.up_bn   = Up3D(b * 16)
        self.up_dec4 = Up3D(b * 8)
        self.up_dec3 = Up3D(b * 4)
        self.up_dec2 = Up3D(b * 2)

        # ── Decoder (mild dropout 0.05) ───────────────────────────────────────
        self.dec4 = ResBlock3D(b * 16 + b * 8,  b * 8,  dropout=0.05)
        self.dec3 = ResBlock3D(b * 8  + b * 4,  b * 4,  dropout=0.05)
        self.dec2 = ResBlock3D(b * 4  + b * 2,  b * 2,  dropout=0.05)
        self.dec1 = ResBlock3D(b * 2  + b,       b,      dropout=0.05)

        # ── Output head ───────────────────────────────────────────────────────
        self.out_conv = nn.Conv3d(b, 1, kernel_size=1)

        # ── ⭐ Boundary Decoder head ───────────────────────────────────────────
        # Shares d2 + d1 features; predicts boundary shell probability and
        # produces a spatial gate that emphasises boundary regions in d1.
        self.bnd_decoder = BoundaryDecoder(ch_d2=b * 2, ch_d1=b)

        # ── ⭐ Deep Supervision auxiliary heads (NEW, training only) ──────────
        if self.deep_sup:
            # aux3: dec3 output → prediction at V/4 resolution
            self.aux3 = nn.Conv3d(b * 4, 1, kernel_size=1)
            # aux2: dec2 output → prediction at V/2 resolution
            self.aux2 = nn.Conv3d(b * 2, 1, kernel_size=1)

    def forward(self, voxels: torch.Tensor, motion: torch.Tensor):
        """
        Args:
            voxels : [B, 2, V, V, V]  – start + end voxel grids
            motion : [B, 6]           – normalised 6DOF delta pose

        Returns (training, deep_sup=True):
            (pred, aux3, aux2)
              pred : [B, 1, V,   V,   V  ]  – main residual prediction
              aux3 : [B, 1, V/4, V/4, V/4]  – auxiliary prediction (deep sup)
              aux2 : [B, 1, V/2, V/2, V/2]  – auxiliary prediction (deep sup)

        Returns (inference, or deep_sup=False):
            pred : [B, 1, V, V, V]  – residual swept-volume probability
        """
        B, _, V1, V2, V3 = voxels.shape

        # ⭐  Early motion fusion – gives encoder spatial context
        motion_map = motion.view(B, self.motion_dim, 1, 1, 1).expand(
            B, self.motion_dim, V1, V2, V3)
        x = torch.cat([voxels, motion_map], dim=1)   # [B, 8, V, V, V]

        # ⭐  FiLM parameters from motion MLP (5 scales: bn+d4+d3+d2+d1)
        film = self.motion_enc(motion)

        # ⭐  HR Detail Path: parallel branch at V, V/2, V/4 (never loses fine detail)
        hr1, hr2, hr3 = self.hr(x)   # [B,hr_ch,V], [B,hr_ch,V/2], [B,hr_ch,V/4]

        # Encoder
        e1 = self.enc1(x)             # [B, b,    V,    V,    V   ]
        e2 = self.enc2(self.pool(e1)) # [B, b*2,  V/2,  V/2,  V/2 ]
        e3 = self.enc3(self.pool(e2)) # [B, b*4,  V/4,  V/4,  V/4 ]
        # ⭐  ASPP: enrich e3 with multi-scale boundary context (rates 1,2,4)
        e3 = self.aspp(e3)            # [B, b*4,  V/4,  V/4,  V/4 ]  (residual)
        e4 = self.enc4(self.pool(e3)) # [B, b*8,  V/8,  V/8,  V/8 ]
        bn = self.bottleneck(self.pool(e4))           # [B, b*16, V/16,V/16,V/16]

        # FiLM: bottleneck
        bn = film_apply(bn, *film[0])

        # ⭐ Decoder: learnable upsample + attention-gated skip + FiLM + HR injection
        e4_att = self.att4(g=bn, x=e4)
        d4 = self.dec4(torch.cat([self.up_bn(bn, e4), e4_att], dim=1))
        d4 = film_apply(d4, *film[1])

        e3_att = self.att3(g=d4, x=e3)
        d3 = self.dec3(torch.cat([self.up_dec4(d4, e3), e3_att], dim=1))
        d3 = d3 + self.hr_proj3(hr3)   # ← inject V/4 high-res boundary features
        d3 = film_apply(d3, *film[2])

        e2_att = self.att2(g=d3, x=e2)
        d2 = self.dec2(torch.cat([self.up_dec3(d3, e2), e2_att], dim=1))
        d2 = d2 + self.hr_proj2(hr2)   # ← inject V/2 high-res boundary features
        d2 = film_apply(d2, *film[3])

        e1_att = self.att1(g=d2, x=e1)
        d1 = self.dec1(torch.cat([self.up_dec2(d2, e1), e1_att], dim=1))
        d1 = d1 + self.hr_proj1(hr1)   # ← inject V full-res boundary features
        d1 = film_apply(d1, *film[4])

        # ⭐ Boundary Decoder: predict boundary shell + gate d1
        # gate_proj is zero-initialised → (1 + 0) = identity at epoch 0.
        # Gradually learns to amplify features near swept-volume surface.
        bnd_pred, bnd_gate = self.bnd_decoder(d2, d1)   # both [B,*,V,V,V]
        d1_gated = d1 * (1.0 + bnd_gate)                # boundary-emphasised

        pred = torch.sigmoid(self.out_conv(d1_gated))   # [B, 1, V, V, V]

        # Return format during training always includes bnd_pred for supervision.
        # Eval mode returns only pred to keep inference simple.
        if self.training:
            if self.deep_sup:
                aux3 = torch.sigmoid(self.aux3(d3))   # [B, 1, V/4, V/4, V/4]
                aux2 = torch.sigmoid(self.aux2(d2))   # [B, 1, V/2, V/2, V/2]
                return pred, aux3, aux2, bnd_pred
            return pred, bnd_pred

        return pred



# =============================================================================
#  ⭐ Direction-3: Swin UNETR (Transformer encoder)
# =============================================================================

# ── Stochastic depth (DropPath) ───────────────────────────────────────────────

def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep).div_(keep)
    return x * mask


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.p, self.training)


# ── Window partition / reverse ────────────────────────────────────────────────

def _win_part(x: torch.Tensor, ws: int) -> torch.Tensor:
    """[B,D,H,W,C] → [nW·B, ws,ws,ws, C]  (non-overlapping local windows)."""
    B, D, H, W, C = x.shape
    x = x.view(B, D // ws, ws, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, ws, ws, ws, C)


def _win_rev(wins: torch.Tensor, ws: int, D: int, H: int, W: int) -> torch.Tensor:
    """Reverse of _win_part → [B, D, H, W, C]."""
    B = wins.shape[0] // (D // ws * H // ws * W // ws)
    x = wins.view(B, D // ws, H // ws, W // ws, ws, ws, ws, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)


# ── Window Self-Attention with 3-D relative-position bias ────────────────────

class WindowAttn3D(nn.Module):
    """Multi-head window self-attention + 3-D relative-position bias.

    Each query token attends only to keys inside the same local window.
    The relative-position bias encodes the spatial relationship between
    every pair of tokens (no absolute positional encoding needed).
    """

    def __init__(self, dim: int, ws: int, num_heads: int):
        super().__init__()
        self.ws = ws
        self.nh = num_heads
        self.scale = (dim // num_heads) ** -0.5

        # Relative-position bias table: (2ws-1)^3 entries × num_heads
        sz = 2 * ws - 1
        self.rpb = nn.Parameter(torch.zeros(sz ** 3, num_heads))
        nn.init.trunc_normal_(self.rpb, std=0.02)

        # Pre-compute index lookup: ws^3 × ws^3  (each entry → row in rpb)
        c = torch.arange(ws)
        g = torch.stack(torch.meshgrid(c, c, c, indexing='ij'))  # [3, ws, ws, ws]
        flat = g.flatten(1)                                       # [3, N]
        rel  = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0)  # [N, N, 3]
        rel  = rel + (ws - 1)
        rel[..., 0] *= sz * sz
        rel[..., 1] *= sz
        self.register_buffer('rpb_idx', rel.sum(-1))              # [N, N]

        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        """x: [nW·B, N, C];  mask: [nW, N, N] or None."""
        B_, N, C = x.shape
        q, k, v = (self.qkv(x).reshape(B_, N, 3, self.nh, C // self.nh)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rpb[self.rpb_idx.view(-1)].view(N, N, self.nh).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW   = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.nh, N, N) + mask[:, None]
            attn = attn.view(-1, self.nh, N, N)
        attn = F.softmax(attn, dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B_, N, C))


# ── Swin Transformer Block ────────────────────────────────────────────────────

class SwinBlock3D(nn.Module):
    """Pre-norm Swin-Transformer block.

    Alternates W-MSA (shift=False) and SW-MSA (shift=True):
      • W-MSA : each token attends within its own window  → local context
      • SW-MSA: windows shifted by ws//2 in all 3 axes   → cross-window context
    The cyclic-shift attention mask prevents information leakage across
    spatially non-adjacent regions after the shift.
    """

    def __init__(self, dim: int, num_heads: int, ws: int = 4,
                 shift: bool = False, mlp_ratio: float = 4.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.ws = ws
        self.ss = ws // 2 if shift else 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttn3D(dim, ws, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hd = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hd), nn.GELU(), nn.Linear(hd, dim))
        self.dp  = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self._mask_cache: dict = {}

    def _get_mask(self, D: int, H: int, W: int, device) -> torch.Tensor:
        key = (D, H, W)
        if key not in self._mask_cache:
            ss, ws = self.ss, self.ws
            img = torch.zeros(1, D, H, W, 1, device=device)
            cnt = 0
            for ds in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                for hs in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                    for ws_ in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                        img[:, ds, hs, ws_, :] = cnt
                        cnt += 1
            mw   = _win_part(img, ws).view(-1, ws ** 3)
            diff = mw.unsqueeze(1) - mw.unsqueeze(2)
            self._mask_cache[key] = (diff.masked_fill(diff != 0, -100.0)
                                         .masked_fill(diff == 0,    0.0))
        return self._mask_cache[key].to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, D, H, W, C]"""
        B, D, H, W, C = x.shape
        ws, ss = self.ws, self.ss
        short = x                    # residual: original (unpadded) x
        # Pad spatial dims to multiples of ws
        pd = (ws - D % ws) % ws
        ph = (ws - H % ws) % ws
        pw = (ws - W % ws) % ws
        if pd or ph or pw:
            x = F.pad(x, (0, 0, 0, pw, 0, ph, 0, pd))
        _, Dp, Hp, Wp, _ = x.shape

        x = self.norm1(x)
        if ss > 0:
            x    = torch.roll(x, shifts=(-ss, -ss, -ss), dims=(1, 2, 3))
            mask = self._get_mask(Dp, Hp, Wp, x.device)
        else:
            mask = None

        wins = _win_part(x, ws).view(-1, ws ** 3, C)
        wins = self.attn(wins, mask=mask)
        x    = _win_rev(wins.view(-1, ws, ws, ws, C), ws, Dp, Hp, Wp)
        if ss > 0:
            x = torch.roll(x, shifts=(ss, ss, ss), dims=(1, 2, 3))
        if pd or ph or pw:
            x = x[:, :D, :H, :W, :].contiguous()

        x = short + self.dp(x)
        x = x + self.dp(self.ffn(self.norm2(x)))
        return x


# ── Patch Merging (2× spatial downsampling) ───────────────────────────────────

class PatchMerging3D(nn.Module):
    """Gather 2³=8 neighbouring tokens, concat, project to 2C channels.

    Equivalent to a learned 2× downsampling with 8× channel aggregation.
    Replaces MaxPool3d in the Swin encoder path.
    Output: [B, D/2, H/2, W/2, 2C].
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(8 * dim)
        self.proj = nn.Linear(8 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W, C = x.shape
        if D % 2 or H % 2 or W % 2:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2, 0, D % 2))
        x = torch.cat([x[:, i::2, j::2, k::2, :]
                       for i in range(2) for j in range(2) for k in range(2)], dim=-1)
        return self.proj(self.norm(x))


# ── Swin Stage ────────────────────────────────────────────────────────────────

class SwinStage3D(nn.Module):
    """Stack of alternating SwinBlock3D + optional PatchMerging at the end."""

    def __init__(self, dim: int, depth: int, num_heads: int, ws: int = 4,
                 downsample: bool = True, dpr: list = None):
        super().__init__()
        dpr = dpr or [0.0] * depth
        self.blocks = nn.ModuleList([
            SwinBlock3D(dim, num_heads, ws=ws, shift=(i % 2 == 1), drop_path=dpr[i])
            for i in range(depth)
        ])
        self.down = PatchMerging3D(dim) if downsample else None

    def forward(self, x: torch.Tensor):
        """Returns (skip [B,D,H,W,C], next_x [B,D/2,H/2,W/2,2C or same])."""
        for blk in self.blocks:
            x = blk(x)
        return x, (self.down(x) if self.down is not None else x)


# ── Swin UNETR 3D ─────────────────────────────────────────────────────────────

class SwinUNETR3D(nn.Module):
    """
    ⭐ Direction-3: Swin UNETR – Swin-Transformer encoder + CNN U-Net decoder.

    Motivation
    ----------
    UNet3D uses local convolutions (RF ≤ ~9 voxels per block).
    Global motion relationships (e.g. "this 270° rotation moves material to
    the opposite side of the grid") require LONG-RANGE context that convolutions
    cannot capture without many pooling stages.
    Swin Transformer provides O(N) attention within local windows AND global
    cross-window context via cyclic shifts – exactly what is needed to link
    distant voxels that participate in the same swept trajectory.

    Architecture
    ------------
    Encoder (Swin Transformer – replaces UNet3D enc2..enc4 + bottleneck):
      enc1  (CNN, no downsampling) : [B, b,    V,    V,    V   ]  ← kept for full-res skip
      Swin-0 (2 blocks, V/2 grid) : [B, b*2,  V/2,  V/2,  V/2 ]  ← skip e2
      Swin-1 (2 blocks, V/4 grid) : [B, b*4,  V/4,  V/4,  V/4 ]  ← skip e3 (+ ASPP)
      Swin-2 (6 blocks, V/8 grid) : [B, b*8,  V/8,  V/8,  V/8 ]  ← skip e4
      Swin-bn(2 blocks, V/16 grid): [B, b*16, V/16, V/16, V/16]  ← bottleneck

    Decoder (CNN – identical to UNet3D for a fair encoder-only comparison):
      Up3D + AttentionGate + ResBlock + FiLM  (same at every level)
      HR Detail Path injected at d3/d2/d1 (same as UNet3D)
      BoundaryDecoder on d2+d1 (same as UNet3D)
      Deep supervision aux heads at d3/d2 (same as UNet3D, optional)

    Args:
        in_ch       : visual input channels (default 2: start + union)
        base_ch     : channels at enc1/Swin-0 (default 32)
        motion_dim  : DOF of motion vector (default 6)
        window_size : Swin local window side (default 4 → 4³=64 tokens/window)
        deep_sup    : auxiliary deep supervision heads (default True)
    """

    def __init__(self, in_ch: int = 2, base_ch: int = 32,
                 motion_dim: int = 6, window_size: int = 4,
                 deep_sup: bool = True):
        super().__init__()
        b  = base_ch
        ws = window_size
        self.motion_dim = motion_dim
        self.deep_sup   = deep_sup
        first_ch = in_ch + motion_dim   # 8 after early broadcast fusion

        # ── enc1: plain CNN at full resolution (same as UNet3D) ───────────────
        self.enc1 = ResBlock3D(first_ch, b)
        self.pool = nn.MaxPool3d(2, 2)    # kept for potential future use

        # ── Patch embed: enc1 → Swin-0 entry  (2× spatial downsample) ─────────
        # Conv3d stride-2 + LayerNorm in channels-last
        self.patch_embed = nn.Conv3d(b, b * 2, kernel_size=2, stride=2, bias=False)
        self.patch_norm  = nn.LayerNorm(b * 2)

        # ── Swin stages (depths 2-2-6-2, standard Swin-Tiny config) ───────────
        total_dp = 2 + 2 + 6 + 2
        dpr = torch.linspace(0, 0.10, total_dp).tolist()   # stochastic depth rates

        def _nh(d: int) -> int:
            return max(1, d // 32)    # one head per 32 channels

        self.swin0  = SwinStage3D(b * 2,  depth=2, num_heads=_nh(b * 2),  ws=ws,
                                  downsample=True,  dpr=dpr[0:2])
        self.swin1  = SwinStage3D(b * 4,  depth=2, num_heads=_nh(b * 4),  ws=ws,
                                  downsample=True,  dpr=dpr[2:4])
        self.swin2  = SwinStage3D(b * 8,  depth=6, num_heads=_nh(b * 8),  ws=ws,
                                  downsample=True,  dpr=dpr[4:10])
        self.swin_bn = SwinStage3D(b * 16, depth=2, num_heads=_nh(b * 16), ws=ws,
                                   downsample=False, dpr=dpr[10:12])
        self.bn_norm = nn.LayerNorm(b * 16)   # final norm on bottleneck features

        # ── ASPP on Swin-1 skip (same as UNet3D enc3 ASPP) ───────────────────
        self.aspp = ASPP3D(b * 4, rates=(1, 2, 4))

        # ── HR Detail Path (identical to UNet3D) ──────────────────────────────
        hr_ch = max(b // 2, 8)
        self.hr_ch = hr_ch
        self.hr = HRDetailPath(first_ch, hr_ch)

        def _zero_proj(ic, oc):
            m = nn.Conv3d(ic, oc, 1, bias=True)
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
            return m
        self.hr_proj3 = _zero_proj(hr_ch, b * 4)
        self.hr_proj2 = _zero_proj(hr_ch, b * 2)
        self.hr_proj1 = _zero_proj(hr_ch, b)

        # ── FiLM motion encoder (identical to UNet3D) ─────────────────────────
        self.motion_enc = MotionEncoder(motion_dim, base_ch)
        self.motion_enc._zero_init_heads()

        # ── Attention Gates (identical channel sizes to UNet3D) ───────────────
        self.att4 = AttentionGate3D(F_g=b * 16, F_l=b * 8,  F_int=b * 4)
        self.att3 = AttentionGate3D(F_g=b * 8,  F_l=b * 4,  F_int=b * 2)
        self.att2 = AttentionGate3D(F_g=b * 4,  F_l=b * 2,  F_int=b)
        self.att1 = AttentionGate3D(F_g=b * 2,  F_l=b,      F_int=max(b // 2, 1))

        # ── Learnable upsampling (identical to UNet3D) ────────────────────────
        self.up_bn   = Up3D(b * 16)
        self.up_dec4 = Up3D(b * 8)
        self.up_dec3 = Up3D(b * 4)
        self.up_dec2 = Up3D(b * 2)

        # ── Decoder residual blocks (identical to UNet3D) ─────────────────────
        self.dec4 = ResBlock3D(b * 16 + b * 8, b * 8,  dropout=0.05)
        self.dec3 = ResBlock3D(b * 8  + b * 4, b * 4,  dropout=0.05)
        self.dec2 = ResBlock3D(b * 4  + b * 2, b * 2,  dropout=0.05)
        self.dec1 = ResBlock3D(b * 2  + b,     b,      dropout=0.05)

        # ── Output head (identical to UNet3D) ─────────────────────────────────
        self.out_conv = nn.Conv3d(b, 1, kernel_size=1)

        # ── Boundary Decoder (identical to UNet3D) ────────────────────────────
        self.bnd_decoder = BoundaryDecoder(ch_d2=b * 2, ch_d1=b)

        # ── Deep Supervision auxiliary heads (identical to UNet3D) ────────────
        if self.deep_sup:
            self.aux3 = nn.Conv3d(b * 4, 1, 1)
            self.aux2 = nn.Conv3d(b * 2, 1, 1)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _cl2cf(t: torch.Tensor) -> torch.Tensor:
        """Channels-last [B,D,H,W,C] → channels-first [B,C,D,H,W]."""
        return t.permute(0, 4, 1, 2, 3).contiguous()

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, voxels: torch.Tensor, motion: torch.Tensor):
        """
        Args:
            voxels : [B, 2, V, V, V]  – start + union voxel grids
            motion : [B, 6]           – normalised 6DOF delta pose
        Returns (training, deep_sup=True):
            (pred, aux3, aux2, bnd_pred)
        Returns (inference, or deep_sup=False):
            pred : [B, 1, V, V, V]
        """
        B, _, V1, V2, V3 = voxels.shape

        # ── Early broadcast motion fusion (same as UNet3D) ────────────────────
        m_vol = motion.view(B, self.motion_dim, 1, 1, 1).expand(B, self.motion_dim, V1, V2, V3)
        x = torch.cat([voxels, m_vol], dim=1)       # [B, 8, V, V, V]

        film     = self.motion_enc(motion)           # 5 × (γ, β)
        hr1, hr2, hr3 = self.hr(x)                  # HR detail features

        # ── CNN enc1 (full resolution, same as UNet3D) ────────────────────────
        e1 = self.enc1(x)                            # [B, b, V, V, V]

        # ── Swin encoder ──────────────────────────────────────────────────────
        # Patch embed: 2× downsample, then LayerNorm in channels-last format
        xe = self.patch_embed(e1)                    # [B, b*2, V/2, V/2, V/2]
        xe = self.patch_norm(                        # norm over C dim
            xe.permute(0, 2, 3, 4, 1).contiguous()  # → [B, V/2, V/2, V/2, b*2]
        )                                            # still [B, V/2, V/2, V/2, b*2]

        # Stage 0 → enc2 equivalent
        s0, xe = self.swin0(xe)                      # [B, V/2, ..., b*2], [B, V/4, ..., b*4]
        e2 = self._cl2cf(s0)                         # [B, b*2, V/2, V/2, V/2]

        # Stage 1 → enc3 equivalent
        s1, xe = self.swin1(xe)                      # [B, V/4, ..., b*4], [B, V/8, ..., b*8]
        e3 = self._cl2cf(s1)                         # [B, b*4, V/4, V/4, V/4]
        e3 = self.aspp(e3)                           # ASPP enrichment (same as UNet3D)

        # Stage 2 → enc4 equivalent
        s2, xe = self.swin2(xe)                      # [B, V/8, ..., b*8], [B, V/16, ..., b*16]
        e4 = self._cl2cf(s2)                         # [B, b*8, V/8, V/8, V/8]

        # Bottleneck stage (no spatial downsample)
        bn_feat, _ = self.swin_bn(xe)                # [B, V/16, V/16, V/16, b*16]
        bn = self._cl2cf(self.bn_norm(bn_feat))      # [B, b*16, V/16, V/16, V/16]

        # ── FiLM: bottleneck ──────────────────────────────────────────────────
        bn = film_apply(bn, *film[0])

        # ── Decoder (IDENTICAL to UNet3D) ─────────────────────────────────────
        e4_att = self.att4(g=bn, x=e4)
        d4 = self.dec4(torch.cat([self.up_bn(bn, e4), e4_att], dim=1))
        d4 = film_apply(d4, *film[1])

        e3_att = self.att3(g=d4, x=e3)
        d3 = self.dec3(torch.cat([self.up_dec4(d4, e3), e3_att], dim=1))
        d3 = d3 + self.hr_proj3(hr3)
        d3 = film_apply(d3, *film[2])

        e2_att = self.att2(g=d3, x=e2)
        d2 = self.dec2(torch.cat([self.up_dec3(d3, e2), e2_att], dim=1))
        d2 = d2 + self.hr_proj2(hr2)
        d2 = film_apply(d2, *film[3])

        e1_att = self.att1(g=d2, x=e1)
        d1 = self.dec1(torch.cat([self.up_dec2(d2, e1), e1_att], dim=1))
        d1 = d1 + self.hr_proj1(hr1)
        d1 = film_apply(d1, *film[4])

        # ── Boundary Decoder (same as UNet3D) ─────────────────────────────────
        bnd_pred, bnd_gate = self.bnd_decoder(d2, d1)
        d1_gated = d1 * (1.0 + bnd_gate)

        pred = torch.sigmoid(self.out_conv(d1_gated))   # [B, 1, V, V, V]

        if self.training:
            if self.deep_sup:
                return pred, torch.sigmoid(self.aux3(d3)), torch.sigmoid(self.aux2(d2)), bnd_pred
            return pred, bnd_pred
        return pred


# =============================================================================
#  Loss functions
# =============================================================================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss – handles class imbalance well in 3D."""
    flat_p = pred.reshape(pred.shape[0], -1)
    flat_t = target.reshape(target.shape[0], -1)
    inter  = (flat_p * flat_t).sum(dim=1)
    denom  = flat_p.sum(dim=1) + flat_t.sum(dim=1)
    return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()


def tversky_loss(pred: torch.Tensor, target: torch.Tensor,
                 alpha: float = 0.3, beta: float = 0.7,
                 smooth: float = 1e-6) -> torch.Tensor:
    """
    ⭐ Tversky loss (Salehi et al. 2017) – asymmetric Dice for edge detail.

    Tversky = TP / (TP + α·FP + β·FN)

    Setting β > α penalises False Negatives more than False Positives.
    For swept-volume boundary prediction:
      FN = missed boundary voxel  → worse for IoU, harder to recover
      FP = extra boundary voxel   → minor IoU penalty, easy to suppress

    With β=0.7, α=0.3:
      Missing a thin boundary shell costs 2.3× more than predicting one extra.
      This asymmetry drives the model to be more recall-oriented at edges.

    Standard Dice is a special case of Tversky with α=β=0.5.

    Args:
        alpha : FP weight (default 0.3)
        beta  : FN weight (default 0.7)  ← higher = more recall-oriented
    """
    flat_p = pred.reshape(pred.shape[0], -1)
    flat_t = target.reshape(target.shape[0], -1)
    tp = (flat_p * flat_t).sum(dim=1)
    fp = (flat_p * (1.0 - flat_t)).sum(dim=1)
    fn = ((1.0 - flat_p) * flat_t).sum(dim=1)
    return (1.0 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()


def focal_loss(pred: torch.Tensor, target: torch.Tensor,
               gamma: float = 2.0) -> torch.Tensor:
    """
    Focal loss (Lin et al. 2017).

    Focal = (1 − p_t)^γ · BCE
    Down-weights easy/confident voxels (p_t close to 1) and focuses
    training on hard boundary voxels (p_t near 0.5) where IoU errors live.
    """
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    pt  = torch.exp(-bce)
    return ((1.0 - pt) ** gamma * bce).mean()


def boundary_loss(pred: torch.Tensor, target: torch.Tensor,
                  boundary_w: float = 3.0,
                  kernel_size: int = 3) -> torch.Tensor:
    """
    ⭐ Boundary-weighted BCE loss (NEW).

    Identifies surface voxels of the GT swept volume using morphological
    dilation − erosion (implemented with max_pool3d, no extra parameters).

        dilated  = max_pool3d(target)              ← grown by 1 voxel
        eroded   = 1 − max_pool3d(1 − target)     ← shrunk by 1 voxel
        boundary = dilated − eroded                ← surface shell

    Loss weight map = 1 + boundary_w · boundary
    → boundary voxels receive (1 + boundary_w)× the standard BCE loss.

    Args:
        pred       : [B, 1, V, V, V]  predicted probabilities
        target     : [B, 1, V, V, V]  binary ground truth
        boundary_w : extra weight at boundary voxels (default 3.0)
        kernel_size: morphological kernel size (default 3 = 1-voxel shell)
    """
    pad = kernel_size // 2
    with torch.no_grad():
        dilated  = F.max_pool3d(target,       kernel_size, stride=1, padding=pad)
        eroded   = 1.0 - F.max_pool3d(1.0 - target, kernel_size, stride=1, padding=pad)
        boundary = (dilated - eroded).clamp(0.0, 1.0)          # [B,1,V,V,V]
        weight   = 1.0 + boundary_w * boundary                 # [B,1,V,V,V]

    bce = F.binary_cross_entropy(pred, target, reduction='none')
    return (bce * weight).mean()


def compute_boundary_gt(target: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Return a binary boundary-shell mask from a binary volume (no grad).

    boundary = dilate(target) − erode(target)   (1-voxel surface shell)
    Used to supervise the BoundaryDecoder head independently of the main loss.
    """
    pad = kernel_size // 2
    with torch.no_grad():
        dilated  = F.max_pool3d(target,             kernel_size, stride=1, padding=pad)
        eroded   = 1.0 - F.max_pool3d(1.0 - target, kernel_size, stride=1, padding=pad)
        return (dilated - eroded).clamp(0.0, 1.0)


def lovász_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Binary Lovász-Softmax loss — probability form (Berman et al. CVPR 2018).

    Bug fix vs. previous version: uses errors = |t − p| instead of
    the logit-hinge formula  1 − p·sign(t).

    The hinge form requires raw unbounded logits.  With sigmoid probabilities
    p ∈ [0,1] it sets background errors = 1+p ≥ 1 (always dominant), while
    foreground errors = 1−p ≤ 1.  That makes ALL voxels sort to the top
    regardless of confidence, producing a dead-flat loss ≈ 1.04 throughout
    training and wasted gradients.

    Correct probability form (Berman et al., Eq. 5):
        error_i = |t_i − p_i|     ∈ [0, 1]
        t=1 → error = 1−p   (miss penalty)
        t=0 → error = p     (false-alarm penalty)
    Sort descending → weight by marginal Jaccard gradient.
    """
    B = pred.shape[0]
    total = pred.new_zeros(1)
    for b in range(B):
        p = pred[b].reshape(-1)
        t = target[b].reshape(-1).float()
        errors = (t - p).abs()                      # |t − p| ∈ [0, 1]
        errors_sorted, perm = torch.sort(errors, descending=True)
        t_sorted = t[perm]
        gts   = t_sorted.sum()
        inter = gts - t_sorted.cumsum(0)
        union = gts + (1.0 - t_sorted).cumsum(0)
        jac   = 1.0 - inter / union.clamp(min=1e-6)
        if jac.numel() > 1:
            jac[1:] = jac[1:] - jac[:-1]
        total = total + torch.dot(errors_sorted, jac.detach())
    return total / B


def combined_loss(pred: torch.Tensor, target: torch.Tensor,
                  alpha: float = 0.3, gamma: float = 2.0,
                  bnd_w: float = 0.15,
                  tv_alpha: float = 0.3, tv_beta: float = 0.7) -> torch.Tensor:
    """
    ⭐ Combined loss: Lovász + α·Focal + bnd_w·BoundaryLoss

    Lovász is the primary signal — directly optimises IoU and breaks
    the 0.80 plateau where Focal+Tversky gradients become misaligned.

    Focal (α=0.3) kept as supplement for stable early-epoch convergence.
    Boundary loss adds focused surface supervision at small cost.

    Args:
        alpha : Focal supplement weight (default 0.3)
        gamma : Focal exponent (default 2)
        bnd_w : boundary loss weight (default 0.15); 0 to disable
    """
    lv = lovász_loss(pred, target)
    fl = focal_loss(pred, target, gamma)
    loss = lv + alpha * fl
    if bnd_w > 0.0:
        loss = loss + bnd_w * boundary_loss(pred, target)
    return loss


# =============================================================================
#  Metrics
# =============================================================================

def compute_iou(pred: torch.Tensor, target: torch.Tensor,
                threshold: float = 0.5) -> float:
    """Batch-averaged 3D volumetric IoU."""
    p = (pred > threshold).float().reshape(pred.shape[0], -1)
    t = target.float().reshape(target.shape[0], -1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) - inter
    iou   = (inter + 1e-6) / (union + 1e-6)
    return iou.mean().item()


# =============================================================================
#  Training / validation loops
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device,
                scaler=None, bnd_head_w: float = 0.4,
                ema: 'ModelEMA | None' = None):
    model.train()
    total_main_loss = total_aux_loss = total_bnd_loss = total_iou = 0.0

    for batch in tqdm(loader, desc='  Train', leave=False):
        voxels = batch['voxels'].to(device)
        motion = batch['motion'].to(device)
        target = batch['target'].to(device)   # residual target
        union  = batch['union'].to(device)    # union(start, end)

        # Boundary GT for BoundaryDecoder supervision (no grad, cheap)
        bnd_gt = compute_boundary_gt(target)   # [B,1,V,V,V]  surface shell

        optimizer.zero_grad()

        def _compute_loss(result):
            """Unpack forward output; compute main + aux-deep-sup + boundary losses."""
            if len(result) == 4:                        # deep_sup=True
                pred_res, aux3, aux2, bnd_pred = result
                t3   = F.adaptive_avg_pool3d(target, aux3.shape[2:])
                t2   = F.adaptive_avg_pool3d(target, aux2.shape[2:])
                main = criterion(pred_res, target)
                aux  = 0.15 * criterion(aux3, t3) + 0.05 * criterion(aux2, t2)
            else:                                       # deep_sup=False
                pred_res, bnd_pred = result
                main = criterion(pred_res, target)
                aux  = pred_res.new_zeros(1)
            # Boundary head: focal loss on 1-voxel surface shell
            bnd  = focal_loss(bnd_pred, bnd_gt, gamma=2.0)
            return pred_res, main, aux, bnd

        if scaler is not None:                          # AMP path
            with torch.cuda.amp.autocast():
                pred_residual, main_loss, aux_loss, bnd_loss = \
                    _compute_loss(model(voxels, motion))
                loss = main_loss + aux_loss + bnd_head_w * bnd_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_residual, main_loss, aux_loss, bnd_loss = \
                _compute_loss(model(voxels, motion))
            loss = main_loss + aux_loss + bnd_head_w * bnd_loss
            loss.backward()
            optimizer.step()

        # ⭐ EMA: update shadow weights after every optimizer step
        if ema is not None:
            ema.update(model)

        # IoU on FULL swept volume (residual + union reconstruction)
        pred_full   = torch.max(pred_residual.detach(), union)
        full_target = torch.clamp(target + union, 0.0, 1.0)
        total_main_loss += main_loss.item()
        total_aux_loss  += aux_loss.item() if isinstance(aux_loss, torch.Tensor) \
                           else float(aux_loss)
        total_bnd_loss  += bnd_loss.item()
        total_iou       += compute_iou(pred_full, full_target)

    n = len(loader)
    return (total_main_loss / n, total_aux_loss / n,
            total_bnd_loss / n, total_iou / n)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = total_iou = 0.0

    for batch in tqdm(loader, desc='  Val  ', leave=False):
        voxels = batch['voxels'].to(device)
        motion = batch['motion'].to(device)
        target = batch['target'].to(device)  # residual target
        union  = batch['union'].to(device)   # union(start, end)

        pred_residual = model(voxels, motion)  # always single tensor in eval mode
        loss = criterion(pred_residual, target)

        # IoU on FULL swept volume (residual + union reconstruction)
        pred_full = torch.max(pred_residual, union)
        full_target = torch.clamp(target + union, 0.0, 1.0)
        total_loss += loss.item()
        total_iou  += compute_iou(pred_full, full_target)

    n = len(loader)
    return total_loss / n, total_iou / n


# =============================================================================
#  3-D Diagnostic Output  (TP / FP / FN / TN as OBJ meshes)
# =============================================================================
# Each epoch writes one OBJ + MTL pair per validation sample.
# The three non-TN classes are separate mesh groups with distinct colours:
#
#   TP  →  green   (0.1, 0.8, 0.1)   swept voxel, correctly predicted
#   FP  →  red     (0.9, 0.1, 0.1)   background, wrongly predicted
#   FN  →  blue    (0.1, 0.3, 0.9)   swept voxel, missed by model
#
# Output per epoch (in  <save_dir>/vis/epoch_NNN/):
#   sample_KK.obj            – open in Blender / MeshLab / Windows 3D Viewer
#   sample_KK.mtl            – material colours (auto-loaded with OBJ)
#   epoch_NNN_summary.txt    – per-sample TP/FP/FN/TN counts, IoU, Prec, Rec
# =============================================================================

try:
    from skimage.measure import marching_cubes
    _HAVE_SKIMAGE = True
except ImportError:
    _HAVE_SKIMAGE = False


# ── colour table: label_id → (name, R, G, B) ─────────────────────────────────
_LABEL_META = {
    1: ('TP', 0.10, 0.80, 0.10),
    2: ('FP', 0.90, 0.10, 0.10),
    3: ('FN', 0.10, 0.30, 0.90),
}


def _write_mtl(path: str) -> None:
    """Write a .mtl file with one material per label class."""
    lines = []
    for lid, (name, r, g, b) in _LABEL_META.items():
        lines += [
            f'newmtl {name}',
            f'Kd {r:.3f} {g:.3f} {b:.3f}',
            f'Ka 0.1 0.1 0.1',
            f'Ks 0.0 0.0 0.0',
            '',
        ]
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def _label_to_obj(label: np.ndarray, obj_path: str,
                  mtl_name: str, step_size: int = 2) -> None:
    """
    Convert a uint8 label volume (0=TN,1=TP,2=FP,3=FN) to a single OBJ file
    with one mesh group per non-TN class.

    step_size=2 halves the marching-cubes resolution for smaller files;
    set to 1 for full resolution.
    """
    if not _HAVE_SKIMAGE:
        raise ImportError(
            "scikit-image is required for OBJ export.\n"
            "Install it with:  pip install scikit-image")

    mtl_lines  = [f'mtllib {mtl_name}']
    v_offset   = 0                          # running vertex index base (1-indexed)

    for lid, (name, *_) in _LABEL_META.items():
        mask = (label == lid).astype(np.float32)
        if mask.sum() == 0:
            continue
        try:
            verts, faces, _, _ = marching_cubes(mask, level=0.5, step_size=step_size)
        except (ValueError, RuntimeError):
            continue                         # label has no surface

        mtl_lines.append(f'\ng {name}')
        mtl_lines.append(f'usemtl {name}')
        for v in verts:
            mtl_lines.append(f'v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}')
        for f_ in faces:
            # OBJ faces are 1-indexed; shift by running offset
            a, b, c = f_[0]+v_offset+1, f_[1]+v_offset+1, f_[2]+v_offset+1
            mtl_lines.append(f'f {a} {b} {c}')
        v_offset += len(verts)

    with open(obj_path, 'w') as f:
        f.write('\n'.join(mtl_lines) + '\n')


def save_3d_diagnostics(model, dataset, device, epoch: int,
                        save_dir: str, n_samples: int = 4,
                        threshold: float = 0.5) -> None:
    """
    For each validation sample write an OBJ mesh that shows exactly where
    the model succeeds and fails in 3-D space.

    Mesh groups:
        TP (green) – swept voxel, correctly predicted
        FP (red)   – background voxel, wrongly predicted  (over-prediction)
        FN (blue)  – swept voxel, missed by model         (under-prediction)

    Open in Blender  : File > Import > Wavefront (.obj)
    Open in MeshLab  : File > Import Mesh
    Open in Windows  : double-click the .obj file (3D Viewer)
    """
    model.eval()
    if not _HAVE_SKIMAGE:
        print("  [vis] skipped – scikit-image not installed "
              "(pip install scikit-image)")
        return

    epoch_dir = os.path.join(save_dir, f'epoch_{epoch:03d}')
    os.makedirs(epoch_dir, exist_ok=True)

    # shared MTL file for all samples this epoch
    mtl_filename = f'epoch_{epoch:03d}_colors.mtl'
    _write_mtl(os.path.join(epoch_dir, mtl_filename))

    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
    summary_lines = [
        f"Epoch {epoch:03d}  –  3-D Diagnostic Summary",
        f"Threshold = {threshold}",
        f"{'Sample':>6}  {'IoU':>6}  {'TP':>8}  {'FP':>8}  {'FN':>8}  {'TN':>10}  "
        f"{'Prec':>6}  {'Rec':>6}",
        "-" * 66,
    ]

    with torch.no_grad():
        for k, idx in enumerate(indices):
            sample  = dataset[idx]
            vox     = sample['voxels'].unsqueeze(0).to(device)
            mot     = sample['motion'].unsqueeze(0).to(device)
            union_t = sample['union'].unsqueeze(0).to(device)

            pred_res  = model(vox, mot)
            pred_full = torch.max(pred_res, union_t)
            pred_prob = pred_full.squeeze().cpu().numpy()          # [V,V,V] float

            union_np = sample['union'].squeeze().numpy()
            resid_np = sample['target'].squeeze().numpy()
            gt       = (np.maximum(union_np, resid_np) > 0.5).astype(np.uint8)
            pred_bin = (pred_prob > threshold).astype(np.uint8)

            # ── TP / FP / FN / TN label map ──────────────────────────────────
            label = np.zeros_like(gt, dtype=np.uint8)
            label[(gt == 1) & (pred_bin == 1)] = 1   # TP
            label[(gt == 0) & (pred_bin == 1)] = 2   # FP
            label[(gt == 1) & (pred_bin == 0)] = 3   # FN
            # TN = 0 (default, not rendered)

            tp = int((label == 1).sum())
            fp = int((label == 2).sum())
            fn = int((label == 3).sum())
            tn = int((label == 0).sum())
            iou  = tp / (tp + fp + fn + 1e-6)
            prec = tp / (tp + fp + 1e-6)
            rec  = tp / (tp + fn + 1e-6)

            # ── save OBJ mesh ─────────────────────────────────────────────────
            base = os.path.join(epoch_dir, f'sample_{k:02d}')
            _label_to_obj(label, base + '.obj', mtl_filename)

            summary_lines.append(
                f"{k:>6}  {iou:>6.4f}  {tp:>8}  {fp:>8}  {fn:>8}  {tn:>10}  "
                f"{prec:>6.4f}  {rec:>6.4f}"
            )

    summary_text = "\n".join(summary_lines) + "\n"
    summary_path = os.path.join(epoch_dir, f'epoch_{epoch:03d}_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    print(summary_text, end='')


def plot_curves(history: dict, save_path: str):
    """Plot and save loss / IoU training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train', lw=2, ms=4)
    ax1.plot(epochs, history['val_loss'],   'r-s', label='Val',   lw=2, ms=4)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Loss'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_iou'], 'b-o', label='Train', lw=2, ms=4)
    ax2.plot(epochs, history['val_iou'],   'r-s', label='Val',   lw=2, ms=4)
    best_idx = int(np.argmax(history['val_iou']))
    best_iou = history['val_iou'][best_idx]
    ax2.scatter(best_idx + 1, best_iou, marker='*', s=200, c='gold', zorder=5,
                label=f'Best {best_iou:.4f} @ ep{best_idx+1}')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('IoU')
    ax2.set_title('3D Volumetric IoU'); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
#  Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='3D Swept Volume Network Training')
    p.add_argument('--data',        default='dataset_3d',  help='dataset directory')
    p.add_argument('--save_dir',    default='runs_3d',     help='output directory')
    p.add_argument('--epochs',      type=int,   default=100)
    p.add_argument('--batch_size',  type=int,   default=2,
                   help='Keep ≤4 for voxel_size=64 on <16 GB GPU')
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--base_ch',     type=int,   default=32,
                   help='First encoder output channels (16=light, 32=default)')
    p.add_argument('--model_type',  type=str,   default='resunet',
                   choices=['resunet', 'swin_unetr'],
                   help='Encoder architecture: resunet (CNN) or swin_unetr (Transformer). '
                        'swin_unetr replaces enc2-bottleneck with Swin-Tiny stages '
                        '(window self-attention + cyclic shift); decoder stays identical.')
    p.add_argument('--window_size', type=int,   default=4,
                   help='Swin UNETR local attention window side length '
                        '(default 4 → 4³=64 tokens/window). '
                        'Must divide all spatial dims at each Swin stage. '
                        'Only used when --model_type swin_unetr.')
    p.add_argument('--alpha',       type=float, default=0.5,
                   help='Focal weight in combined loss (0=pure Dice, 1=pure Focal)')
    p.add_argument('--boundary_w',  type=float, default=0.15,
                   help='Boundary-weighted loss coefficient (0=disabled). '
                        'Keep small (0.1-0.2): Focal+Tversky already handle boundaries.')
    p.add_argument('--tv_beta',     type=float, default=0.7,
                   help='Tversky FN weight (kept for compat; Lovász is now primary)')
    p.add_argument('--ema_decay',   type=float, default=0.9999,
                   help='EMA shadow weight decay (default 0.9999 ≈ 10k-step window). '
                        'Higher = more smoothing. Validation always uses EMA weights.')
    p.add_argument('--bnd_head_w',  type=float, default=5.0,
                   help='Weight for BoundaryDecoder supervision loss (default 5.0). '
                        'High weight needed: raw focal boundary loss ~0.007 vs main '
                        'loss ~0.31, so 5.0× brings it to ~5%% of total gradient. '
                        'Set 0 to disable boundary head training.')
    p.add_argument('--cosine_lr',   action='store_true',
                   help='Use CosineAnnealingLR instead of ReduceLROnPlateau. '
                        'Recommended: avoids premature LR collapse. '
                        'Use with --epochs 150 for best results.')
    p.add_argument('--no_deep_sup', action='store_true',
                   help='Disable deep supervision auxiliary heads')
    p.add_argument('--voxel_size',  type=int,   default=64)
    p.add_argument('--val_split',   type=float, default=0.1)
    p.add_argument('--workers',     type=int,   default=2)
    p.add_argument('--vis_every',   type=int,   default=5,
                   help='Visualise validation samples every N epochs (0=off)')
    p.add_argument('--amp',         action='store_true',
                   help='Use automatic mixed precision (CUDA only)')
    p.add_argument('--resume',      default=None,
                   help='Path to checkpoint to resume training')
    return p.parse_args()


def find_dataset(requested: str) -> str:
    """Search several common locations for the dataset directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        requested,
        os.path.join(script_dir, requested),
        os.path.join(script_dir, '../dataset_3d'),
        os.path.join(script_dir, 'dataset_3d'),
    ]
    for c in candidates:
        if os.path.isdir(c) and any(
                f.startswith('sample_') and f.endswith('.npz')
                for f in os.listdir(c)):
            return c
    raise FileNotFoundError(
        f"Dataset not found. Tried: {candidates}\n"
        "Run  python ghd_3d.py  to generate the dataset first.")


def main():
    args = parse_args()
    deep_sup = not args.no_deep_sup

    # ── output dirs ──────────────────────────────────────────────────────────
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.save_dir, 'checkpoints')
    vis_dir  = os.path.join(args.save_dir, 'vis')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(vis_dir,  exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = args.amp and device.type == 'cuda'

    print(f"\n{'='*64}")
    print("3D Swept Volume Network  –  Training")
    print(f"{'='*64}")
    print(f"  Device        : {device}"
          + (" (AMP enabled)" if use_amp else ""))
    print(f"  Voxel size    : {args.voxel_size}³")
    print(f"  Base ch       : {args.base_ch}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Epochs        : {args.epochs}")
    print(f"  LR            : {args.lr}")
    print(f"  Loss          : Lovász + {args.alpha}·Focal"
          + (f" + {args.boundary_w}·Boundary" if args.boundary_w > 0 else ""))
    print(f"  Boundary head : {args.bnd_head_w}·FocalBnd  (BoundaryDecoder gate on d1)")
    print(f"  EMA decay     : {args.ema_decay}  (val always on EMA weights)")
    print(f"  LR schedule   : {'CosineAnnealing' if args.cosine_lr else 'ReduceLROnPlateau'}")
    print(f"  Deep sup      : {deep_sup}")
    print(f"  Model type    : {args.model_type}"
          + (f"  window={args.window_size}³" if args.model_type == 'swin_unetr' else ""))
    print(f"  Attention gates: True")
    print(f"{'='*64}\n")

    # ── dataset ──────────────────────────────────────────────────────────────
    data_dir = find_dataset(args.data)
    print(f"Dataset : {data_dir}")

    ds_aug   = SweptVolumeDataset3D(data_dir, augment=True)
    ds_plain = SweptVolumeDataset3D(data_dir, augment=False)
    val_n    = max(1, int(len(ds_plain) * args.val_split))
    train_n  = len(ds_plain) - val_n
    all_idx  = torch.randperm(len(ds_plain),
                              generator=torch.Generator().manual_seed(42)).tolist()
    train_idx, val_idx = all_idx[:train_n], all_idx[train_n:]
    train_ds = torch.utils.data.Subset(ds_aug,   train_idx)
    val_ds   = torch.utils.data.Subset(ds_plain, val_idx)

    print(f"  Train samples : {train_n}  (augment=True)")
    print(f"  Val   samples : {val_n}  (augment=False)\n")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.workers,
                              pin_memory=(device.type == 'cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=(device.type == 'cuda'))

    # ── model ─────────────────────────────────────────────────────────────────
    if args.model_type == 'swin_unetr':
        model = SwinUNETR3D(in_ch=2, base_ch=args.base_ch, motion_dim=6,
                            window_size=args.window_size,
                            deep_sup=deep_sup).to(device)
        print(f"Architecture     : SwinUNETR3D  (window_size={args.window_size})")
    else:
        model = UNet3D(in_ch=2, base_ch=args.base_ch, motion_dim=6,
                       deep_sup=deep_sup).to(device)
        print(f"Architecture     : UNet3D (ResUNet + AttGate + HR + ASPP + BndDecoder)")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters : {total_params:,}")

    V = args.voxel_size
    enc1_mb = args.batch_size * (2 + 6 + args.base_ch * 2) * V**3 * 4 / 1e6
    print(f"  Approx peak GPU (enc1 feature maps) : ~{enc1_mb:.0f} MB\n")

    # ── ⭐ EMA: exponential moving average of model weights ────────────────────
    ema = ModelEMA(model, decay=args.ema_decay)

    criterion = lambda p, t: combined_loss(
        p, t, alpha=args.alpha, gamma=2.0, bnd_w=args.boundary_w)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.cosine_lr:
        # Smooth decay 1e-3 → 1e-6 over all epochs; no premature LR collapse.
        # Recommended with --epochs 150 to allow full cosine cycle.
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # ── optional resume ───────────────────────────────────────────────────────
    start_epoch   = 1
    best_val_iou  = 0.0
    history = dict(train_loss=[], train_iou=[], val_loss=[], val_iou=[])

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        # strict=False: backbone weights transfer; new components (attn gates,
        # aux heads) initialise from scratch – safe for architecture upgrades.
        missing, unexpected = model.load_state_dict(
            ckpt['model_state_dict'], strict=False)
        if missing:
            print(f"  [resume] New params (random init): {len(missing)} keys")
        if unexpected:
            print(f"  [resume] Ignored keys: {len(unexpected)}")
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch  = ckpt.get('epoch', 0) + 1
        best_val_iou = ckpt.get('best_val_iou', 0.0)
        history      = ckpt.get('history', history)
        if 'ema_state_dict' in ckpt:
            ema.load_state_dict(ckpt['ema_state_dict'])
            print(f"  [resume] EMA state restored  (step={ema.step})")
        print(f"Resumed from {args.resume}  (epoch {start_epoch-1},"
              f" best_val_iou={best_val_iou:.4f})\n")

    # ── save config ───────────────────────────────────────────────────────────
    cfg = vars(args)
    cfg['data_dir']  = data_dir
    cfg['n_params']  = total_params
    cfg['deep_sup']  = deep_sup
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    # ── training loop ─────────────────────────────────────────────────────────
    print(f"{'='*64}")
    print("Starting training …")
    print(f"{'='*64}\n")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")

        train_loss, train_aux_loss, train_bnd_loss, train_iou = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            bnd_head_w=args.bnd_head_w, ema=ema)

        # ⭐ Validate on EMA weights (smoother, more stable IoU)
        with ema.context(model):
            val_loss, val_iou = validate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)

        old_lr = optimizer.param_groups[0]['lr']
        if args.cosine_lr:
            scheduler.step()          # CosineAnnealingLR: step every epoch
        else:
            scheduler.step(val_iou)   # ReduceLROnPlateau: step with metric
        new_lr = optimizer.param_groups[0]['lr']
        lr_tag = f' → {new_lr:.2e} (reduced)' if new_lr < old_lr * 0.99 else ''

        # train_loss = main head only (comparable with val_loss)
        # train_aux_loss = deep supervision auxiliary heads (training signal only)
        # train_bnd_loss = boundary decoder head loss (boundary shell supervision)
        aux_tag = f'  aux={train_aux_loss:.4f}' if train_aux_loss > 0 else ''
        bnd_tag = f'  bnd={train_bnd_loss:.4f}'
        ema_tag = f'  [EMA step={ema.step}]' if epoch == 1 else ''
        print(f"  loss  train={train_loss:.4f}  val={val_loss:.4f}{aux_tag}{bnd_tag}{ema_tag}")
        print(f"  IoU   train={train_iou:.4f}  val={val_iou:.4f}  (EMA)")
        print(f"  lr={old_lr:.2e}{lr_tag}")

        # ── checkpoint ────────────────────────────────────────────────────────
        improved = val_iou > best_val_iou
        if improved:
            best_val_iou = val_iou
            torch.save({
                'epoch':              epoch,
                'model_state_dict':   model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_state_dict':     ema.state_dict(),
                'best_val_iou':       best_val_iou,
                'history':            history,
                'config':             cfg,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  ✓ best model saved  (val_iou={best_val_iou:.4f}, EMA)")

        if epoch % 10 == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({
                'epoch':              epoch,
                'model_state_dict':   model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_state_dict':     ema.state_dict(),
                'best_val_iou':       best_val_iou,
                'history':            history,
                'config':             cfg,
            }, os.path.join(ckpt_dir, f'ckpt_ep{epoch:04d}.pth'))

        if args.vis_every > 0 and epoch % args.vis_every == 0:
            save_3d_diagnostics(model, val_ds, device, epoch, vis_dir, n_samples=4)
            print(f"  ✓ 3-D diagnostics → {vis_dir}/epoch_{epoch:03d}/")

        plot_curves(history, os.path.join(args.save_dir, 'training_curves.png'))
        print()

    # ── final checkpoint ─────────────────────────────────────────────────────
    torch.save({
        'epoch':              args.epochs,
        'model_state_dict':   model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'ema_state_dict':     ema.state_dict(),
        'best_val_iou':       best_val_iou,
        'history':            history,
        'config':             cfg,
    }, os.path.join(args.save_dir, 'final_model.pth'))

    print(f"\n{'='*64}")
    print("Training complete!")
    print(f"  Best val IoU  : {best_val_iou:.4f}")
    print(f"  Checkpoints   : {ckpt_dir}/")
    print(f"  Best model    : {args.save_dir}/best_model.pth")
    print(f"  Curves        : {args.save_dir}/training_curves.png")
    print(f"{'='*64}\n")


if __name__ == '__main__':
    main()
