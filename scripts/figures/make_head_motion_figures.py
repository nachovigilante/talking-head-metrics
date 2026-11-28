"""Head rotation and motion beats (Figures 4.3 and 4.4).

fig_rotacion_cabeza.pdf: the FLAME head in three-quarter view, with the three
axes of its global rotation through the neck joint, and the head rotated by
-20 and +20 degrees about each axis.

fig_pulsos_movimiento.pdf: the components of the head rotation of a
ground-truth clip and the magnitude of its angular velocity in SO(3), with the
threshold and the detected beats. Labels are in Spanish.

    python -m scripts.figures.make_head_motion_figures [--clip VIDEO_ID] [--out-dir DIR]
"""
import argparse
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from metrics.bas.so3_beat_detector import SO3BeatDetector
from utils.flame_utils import get_flame_model
from utils.protocol_utils import FIGURES_DIR, FPS, GT_NPZ_DIR, MANIFEST_PATH, load_rot_gt

warnings.filterwarnings('ignore')

mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

CLIP = 'ZyUCcfMcmyE'
ANGLE = 20  # degrees
C_FACE, C_EDGE, C_BEAT = '#f4f1ec', '#cfc6b8', '#7c3aed'
# FLAME axis, name, color, drawn length (m), label alignment
AXES = [
    (0, 'cabeceo', '#2563eb', 0.17, dict(ha='center', va='top')),
    (1, 'giro', '#d97706', 0.25, dict(ha='center', va='bottom')),
    (2, 'inclinación', '#0f766e', 0.21, dict(ha='right', va='center')),
]

flame = get_flame_model(device=torch.device('cpu'))
FACES = flame.faces_tensor.cpu().numpy()


def head_vertices(rotvec=(0, 0, 0)):
    """Neutral FLAME head with a global rotation (axis-angle), before centering."""
    pose = torch.zeros(1, 6)
    pose[0, :3] = torch.tensor(rotvec, dtype=torch.float32)
    with torch.no_grad():
        v, _, _ = flame(shape_params=torch.zeros(1, 100), expression_params=torch.zeros(1, 50),
                        pose_params=pose)
    return v[0].numpy()


# FLAME rotates the head about its first joint, the neck; the drawings are centered on it.
NECK = (flame.J_regressor.cpu().numpy() @ head_vertices())[0]


def camera(yaw, pitch):
    """Rotation of the view: yaw about the vertical axis, then pitch, in degrees."""
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def projected_head(cam, rotvec=(0, 0, 0)):
    return (head_vertices(rotvec) - NECK) @ cam.T


def draw_head(ax, v, lw=0.15):
    """Mesh triangles painted from back to front."""
    order = np.argsort(v[FACES][:, :, 2].mean(axis=1))
    ax.add_collection(PolyCollection(v[FACES][order][:, :, :2], facecolors=C_FACE, edgecolors=C_EDGE,
                                     linewidths=lw, zorder=1))


def draw_axes(ax, cam, radius=0.022):
    """Each axis from the neck, with an arc near its tip showing the sense of rotation."""
    s = np.linspace(0.25 * np.pi, 1.85 * np.pi, 60)
    ax.plot(0, 0, 'o', color='#334155', ms=2.5, zorder=6)
    for idx, name, color, length, align in AXES:
        e = np.eye(3)[idx]
        a, b = np.eye(3)[(idx + 1) % 3], np.eye(3)[(idx + 2) % 3]
        tip = cam @ (length * e)
        ax.add_patch(FancyArrowPatch((0, 0), tip[:2], arrowstyle='-|>', mutation_scale=7,
                                     color=color, lw=1.0, zorder=5, shrinkA=0, shrinkB=0))
        center = (length - 0.03) * e
        arc = np.array([cam @ (center + radius * (np.cos(t) * a + np.sin(t) * b)) for t in s])
        ax.plot(arc[:, 0], arc[:, 1], color=color, lw=0.9, zorder=5)
        ax.add_patch(FancyArrowPatch(arc[-3, :2], arc[-1, :2], arrowstyle='-|>', mutation_scale=6,
                                     color=color, lw=0.9, zorder=5))
        if align['va'] == 'top':  # label below the arc
            pos = cam @ center - np.array([0, radius + 0.012, 0])
        else:  # label past the tip
            pos = cam @ ((length + radius + 0.012) * e)
        ax.text(pos[0], pos[1], name, color=color, fontsize=8, zorder=6, **align)


def make_rotation_figure(out):
    cam = camera(yaw=-35, pitch=12)
    fig = plt.figure(figsize=(6.3, 2.7))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1], wspace=0.08, hspace=0.25)

    ax = fig.add_subplot(gs[:, 0])
    draw_head(ax, projected_head(cam))
    draw_axes(ax, cam)
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.margins(0.08)
    ax.axis('off')

    heads = {}
    for idx, *_ in AXES:
        for sign in (-1, 1):
            rotvec = np.zeros(3)
            rotvec[idx] = sign * np.radians(ANGLE)
            heads[idx, sign] = projected_head(cam, rotvec)
    # same limits for the six small heads, so that they share the scale
    xy = np.concatenate([v[:, :2] for v in heads.values()])
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    pad = 0.04 * max(x1 - x0, y1 - y0)

    for col, (idx, name, color, *_) in enumerate(AXES):
        for row, sign in enumerate((-1, 1)):
            ax = fig.add_subplot(gs[row, col + 1])
            draw_head(ax, heads[idx, sign], lw=0.08)
            ax.set_aspect('equal')
            ax.set_xlim(x0 - pad, x1 + pad)
            ax.set_ylim(y0 - pad, y1 + pad)
            ax.axis('off')
            if row == 0:
                ax.set_title(name, color=color, fontsize=8, pad=2)
            ax.text(0.5, -0.02, f'{sign * ANGLE:+d}°'.replace('-', '−'), transform=ax.transAxes,
                    fontsize=7, ha='center', va='top')

    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def make_beats_figure(clip, out):
    manifest = pd.read_csv(MANIFEST_PATH).set_index('video_id')
    rot = load_rot_gt(GT_NPZ_DIR / manifest.loc[clip, 'gt_npz'], torch.device('cpu'))
    omega = SO3BeatDetector().detect_all_beats_so3(rot)['omega']
    to_deg_s = FPS * 180 / np.pi  # rad/frame to degrees/s

    fig, (ax_rot, ax_w) = plt.subplots(2, 1, figsize=(6.3, 2.6), sharex=True,
                                       gridspec_kw=dict(hspace=0.3))
    t = np.arange(len(rot)) / FPS
    for idx, name, color, *_ in AXES:
        ax_rot.plot(t, np.degrees(rot[:, idx]), color=color, lw=0.9, label=name)
    ax_rot.set_ylabel('rotación (°)')

    mag = omega['magnitude'] * to_deg_s
    tw = (np.arange(len(mag)) + omega['frame_offset']) / FPS
    peaks = omega['peak_indices']
    ax_w.plot(tw, mag, color='#334155', lw=0.9)
    ax_w.axhline(omega['threshold'] * to_deg_s, color='#94a3b8', lw=0.6, ls='--')
    ax_w.plot(tw[peaks], mag[peaks], 'v', color=C_BEAT, ms=5)
    for x in tw[peaks]:
        ax_rot.axvline(x, color=C_BEAT, lw=0.5, alpha=0.35)
        ax_w.axvline(x, color=C_BEAT, lw=0.5, alpha=0.35)
    ax_w.set_ylabel(r'$\|\omega\|$ (°/s)')
    ax_w.set_xlabel('Tiempo (s)')
    ax_w.set_xlim(0, t[-1])

    handles, labels = ax_rot.get_legend_handles_labels()
    handles.append(Line2D([], [], marker='v', color=C_BEAT, ls='none', ms=5))
    labels.append('pulso de movimiento')
    ax_rot.legend(handles, labels, frameon=False, fontsize=7, ncol=4, loc='lower left',
                  bbox_to_anchor=(0, 1.0), handlelength=1.5, columnspacing=1.2)

    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--clip', default=CLIP, help='video_id in data/manifest_canonical.csv')
    parser.add_argument('--out-dir', type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_rotation_figure(args.out_dir / 'fig_rotacion_cabeza.pdf')
    make_beats_figure(args.clip, args.out_dir / 'fig_pulsos_movimiento.pdf')
    print(f'wrote {args.out_dir}/fig_rotacion_cabeza.pdf and fig_pulsos_movimiento.pdf')


if __name__ == '__main__':
    main()
