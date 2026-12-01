"""Render the README's identity-models figure: every identity backend on one SOMA
skeleton, animated by the same motion.

Each backend (SOMA, MHR, Anny, GarmentMeasurements — labelled GM, as in upstream's
teaser — SMPL-X, SMPL) is a
``SOMALayer`` built as upstream's ``tools/demo_soma_vis.py`` builds it, at its
neutral identity, and all of them are posed with the same frames of
``example_animation.usd`` (read through :meth:`SOMALayer.load_motion`). The
bodies are drawn see-through over their skeleton in a grid (3 by 2 by default),
with one fixed camera and one floor (the style of ``demo_soma_vis.py
--side-by-side``).

By default the animation follows upstream's README teaser,
``assets/images/soma-in-action.gif`` (``docs/tools.md``): the first 640 frames
of the clip, every second one played at 12 fps (the clip is 24 fps, so real
time), with the procedural rig and pose correctives on. A ``.png`` output
renders the single ``--frame`` instead.

Usage::

    python tools/pipeline/render_identity_models.py     # -> assets/media/identity_models.gif
    python tools/pipeline/render_identity_models.py --output still.png --frame 58
    python tools/pipeline/render_identity_models.py --frames 0:931:2 --tile 320

The figure used to be a still of ``demo_soma_vis.py --side-by-side`` without a
motion, whose synthetic sway rotates every joint — the pelvis, spine, neck and
head by up to 23° each — and feeds the SMPL-family columns SOMA's rotations by
joint index; the heads came out tilted.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

# (label, identity_model_type), in the README figure's order.
MODELS = [("SOMA", "soma"), ("MHR", "mhr"), ("Anny", "anny"), ("GM", "garment"),
          ("SMPL-X", "smplx"), ("SMPL", "smpl")]
HEAD_CHAIN = ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")


def _pipeline_demo():
    """tools/pipeline/demo_soma_vis.py (its render helpers), loaded by path:
    tools/demo_soma_vis.py, the upstream port, has the same module name."""
    spec = importlib.util.spec_from_file_location(
        "pipeline_demo_soma_vis", Path(__file__).resolve().parent / "demo_soma_vis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identity(layer, identity_model_type):
    """The backend's neutral identity, as upstream's demo sets it without --random-shape."""
    im = layer.identity_model
    if identity_model_type == "anny":
        anny = im.identity_model
        return ({k: np.full((1,), 0.5, np.float32) for k in anny.phenotype_labels},
                {k: np.zeros((1,), np.float32) for k in anny.local_change_labels})
    coeffs = np.zeros((1, im.num_identity_coeffs), np.float32)
    if identity_model_type == "mhr":
        return coeffs, np.zeros((1, im.num_scale_params), np.float32)
    return coeffs, None


def _angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _frame_indices(spec: str, n: int) -> list[int]:
    """'start:stop:step' (Python slice syntax) over the motion's n frames."""
    parts = [int(x) if x else None for x in spec.split(":")]
    return list(range(n))[slice(*parts)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", default=str(REPO / "assets" / "media" / "identity_models.gif"),
                   help=".gif: animate --frames; .png: render the single --frame")
    p.add_argument("--frames", default="0:640:2",
                   help="frames of the motion to animate, start:stop:step (default 0:640:2, "
                        "upstream's teaser)")
    p.add_argument("--fps", type=float, default=12.0, help="GIF frame rate (default 12)")
    p.add_argument("--frame", type=int, default=58,
                   help="the frame a .png renders (default 58: relaxed stance, head forward)")
    p.add_argument("--motion", default=None,
                   help="motion file (default: example_animation.usd from the data root)")
    p.add_argument("--models", default=",".join(t for _, t in MODELS),
                   help="identity backends, in column order")
    p.add_argument("--rig", choices=["procedural", "legacy"], default="procedural",
                   help="skinning rig (default procedural, as upstream's teaser)")
    p.add_argument("--no-correctives", dest="correctives", action="store_false",
                   help="skip the pose correctives (on by default, as upstream's teaser)")
    p.add_argument("--tile", type=int, default=288, help="square tile size in pixels")
    p.add_argument("--columns", type=int, default=3,
                   help="tiles per row (default 3: a 3x2 grid for the six backends)")
    p.add_argument("--body-alpha", type=float, default=0.6)
    p.add_argument("--data-root", default=None)
    args = p.parse_args()

    from _common import ensure_headless_gl
    ensure_headless_gl()                       # before the first pyrender import
    import jax.numpy as jnp
    from PIL import Image

    from soma_jax import SOMALayer, SOMAParams
    from soma_jax.assets import data_root as default_data_root

    demo = _pipeline_demo()
    data_root = Path(args.data_root) if args.data_root else default_data_root()
    motion = args.motion or str(data_root / "example_animation.usd")
    out_path = Path(args.output)
    animate = out_path.suffix.lower() == ".gif"
    labels = dict((t, label) for label, t in MODELS)
    wanted = [t.strip() for t in args.models.split(",") if t.strip()]
    procedural = args.rig == "procedural"

    pose = transl = None
    columns = []
    for t in wanted:
        kwargs = {"gender": "neutral"} if t == "smpl" else {}
        layer = SOMALayer.from_upstream_assets(identity_model_type=t, procedural=procedural,
                                               identity_model_kwargs=kwargs,
                                               data_root=str(data_root))
        if pose is None:
            all_pose, all_transl, _ = layer.load_motion(motion)
            n = all_pose.shape[0]
            frames = _frame_indices(args.frames, n) if animate else [args.frame]
            if not frames or not all(0 <= f < n for f in frames):
                sys.exit(f"frames {args.frames if animate else args.frame} outside the "
                         f"motion's {n} frames")
            pose = jnp.asarray(np.asarray(all_pose)[frames])
            transl = jnp.asarray(np.asarray(all_transl)[frames])
            body = [str(x) for x in list(layer.public_joint_names)[1:]]   # no virtual Root
            chain = [sum(_angle_deg(np.asarray(pose[i, body.index(j)])) for j in HEAD_CHAIN)
                     for i in range(len(frames))]
            print(f"{Path(motion).name}: frames {frames[0]}..{frames[-1]} ({len(frames)}); "
                  f"spine-neck-head rotation {min(chain):.1f}-{max(chain):.1f} deg summed over "
                  f"{', '.join(HEAD_CHAIN)}")
        coeffs, scale = _identity(layer, t)
        if not isinstance(coeffs, dict):
            coeffs = jnp.asarray(coeffs)
            scale = None if scale is None else jnp.asarray(scale)
        out = layer(SOMAParams(poses=pose, transl=transl, identity_coeffs=coeffs,
                               scale_params=scale),
                    apply_correctives=args.correctives,
                    repose_to_bind_pose=args.correctives or procedural)
        verts = np.asarray(out.vertices, np.float64)              # (F, V, 3)
        joints = np.asarray(out.joints, np.float64)               # (F, J, 3)
        # Keep every body in place over the origin (the clip's root drift
        # removed) and on y = 0 at its lowest point over the whole clip, so
        # each stands on the floor and any jump still shows.
        offset = np.zeros((len(verts), 1, 3))
        offset[:, 0, 0], offset[:, 0, 2] = np.asarray(transl)[:, 0], np.asarray(transl)[:, 2]
        offset[:, 0, 1] = verts[..., 1].min()
        verts, joints = verts - offset, joints - offset
        joints = demo._mask_nonanatomical_joints(joints.copy(), layer.public_joint_names)
        parents = np.asarray(layer.public_rig_view()["joint_parent_ids"])
        columns.append((labels.get(t, t), verts, np.asarray(layer.faces), joints, parents))
        print(f"  {labels.get(t, t):8s} {verts.shape[1]:6d} vertices, "
              f"{verts[..., 1].max():.2f} m tallest")

    # One fixed camera for every frame and column, framed on the union of all
    # bodies over the whole clip (the side-by-side demo's framing), looking at
    # their fronts.
    allv = np.concatenate([c[1].reshape(-1, 3) for c in columns])
    lo, hi = allv.min(0), allv.max(0)
    center, span = (lo + hi) / 2, hi - lo
    fov_y, margin = np.pi / 3.0, 1.05
    dist = (max(span[1], span[0]) * 0.5 * margin) / np.tan(fov_y / 2) + span[2] * 0.5
    cam = np.eye(4, dtype=np.float32)
    cam[:3, 3] = center + np.array([0.0, 0.0, dist])
    print(f"camera: target {np.round(center, 2).tolist()} m, span {np.round(span, 2).tolist()} m, "
          f"distance {dist:.2f} m")

    images = []
    for fi in range(len(columns[0][1])):
        tiles = []
        for label, verts, faces, joints, parents in columns:
            img = demo.render_mesh_png(verts[fi], faces, None, args.tile, args.tile,
                                       color=demo._MODEL_COLORS[label], joints=joints[fi],
                                       parents=parents, body_alpha=args.body_alpha,
                                       camera_pose=cam, ground=True)
            tiles.append(demo._annotate(img, label))
        rows = [tiles[i:i + args.columns] for i in range(0, len(tiles), args.columns)]
        blank = np.full_like(tiles[0], 255)
        rows[-1] = rows[-1] + [blank] * (len(rows[0]) - len(rows[-1]))
        images.append(Image.fromarray(np.concatenate(
            [np.concatenate(r, axis=1) for r in rows], axis=0)))
        if animate and (fi + 1) % 40 == 0:
            print(f"  rendered {fi + 1}/{len(columns[0][1])} frames")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if animate:
        frames_p = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in images]
        frames_p[0].save(out_path, save_all=True, append_images=frames_p[1:],
                         duration=int(round(1000.0 / args.fps)), loop=0, optimize=True)
    else:
        images[0].save(out_path, optimize=True)
    size = out_path.stat().st_size / 2**20
    print(f"wrote {out_path} ({images[0].width}x{images[0].height}, {len(images)} frame(s), "
          f"{size:.1f} MiB)")


if __name__ == "__main__":
    main()
