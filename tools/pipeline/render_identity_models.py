"""Render the README's identity-models figure: every identity backend on one SOMA
skeleton, posed with the same frame of upstream's example motion.

Each backend (SOMA, MHR, Anny, GarmentMeasurement, SMPL-X, SMPL) is a
``SOMALayer`` built as upstream's ``tools/demo_soma_vis.py`` builds it, at its
neutral identity, and all of them are posed with one frame of
``example_animation.usd`` (read through :meth:`SOMALayer.load_motion`). The
bodies are drawn see-through over their skeleton, side by side, with one camera
and one floor (the style of ``demo_soma_vis.py --side-by-side``).

The default frame (58) is a relaxed stance: hands hanging about 11 cm below the
hips, square hips, and a straight spine, neck and head (6° summed over that
chain), so every head faces forward. The script prints that chain's rotation
for the frame it renders.

Usage::

    python tools/pipeline/render_identity_models.py     # -> assets/media/identity_models.png
    python tools/pipeline/render_identity_models.py --frame 637 --output /tmp/ids.png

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
MODELS = [("SOMA", "soma"), ("MHR", "mhr"), ("Anny", "anny"), ("Garment", "garment"),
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--frame", type=int, default=58,
                   help="frame of example_animation.usd to pose (default 58: relaxed stance)")
    p.add_argument("--motion", default=None,
                   help="motion file (default: example_animation.usd from the data root)")
    p.add_argument("--models", default=",".join(t for _, t in MODELS),
                   help="identity backends, in column order")
    p.add_argument("--tile", type=int, default=384, help="square tile size in pixels")
    p.add_argument("--body-alpha", type=float, default=0.6)
    p.add_argument("--data-root", default=None)
    p.add_argument("--output", default=str(REPO / "assets" / "media" / "identity_models.png"))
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
    labels = dict((t, label) for label, t in MODELS)
    wanted = [t.strip() for t in args.models.split(",") if t.strip()]

    pose = transl = None
    columns = []
    for t in wanted:
        kwargs = {"gender": "neutral"} if t == "smpl" else {}
        layer = SOMALayer.from_upstream_assets(identity_model_type=t, procedural=False,
                                               identity_model_kwargs=kwargs,
                                               data_root=str(data_root))
        if pose is None:
            all_pose, all_transl, _ = layer.load_motion(motion)
            f = args.frame
            if not 0 <= f < all_pose.shape[0]:
                sys.exit(f"--frame {f} outside the motion's {all_pose.shape[0]} frames")
            pose, transl = jnp.asarray(all_pose[f:f + 1]), jnp.asarray(all_transl[f:f + 1])
            names = list(layer.public_joint_names)
            body = [str(n) for n in names[1:]]                  # load_motion drops the Root
            chain = sum(_angle_deg(np.asarray(pose[0, body.index(n)])) for n in HEAD_CHAIN)
            print(f"frame {f} of {Path(motion).name}: spine-neck-head rotation {chain:.1f} deg "
                  f"summed over {', '.join(HEAD_CHAIN)}")
        coeffs, scale = _identity(layer, t)
        if not isinstance(coeffs, dict):
            coeffs = jnp.asarray(coeffs)
            scale = None if scale is None else jnp.asarray(scale)
        out = layer(SOMAParams(poses=pose, transl=transl, identity_coeffs=coeffs,
                               scale_params=scale),
                    apply_correctives=False, repose_to_bind_pose=False)
        verts = np.asarray(out.vertices[0], np.float64)
        joints = np.asarray(out.joints[0], np.float64)
        # Stand every body on y = 0 over the origin: same floor, same camera.
        offset = np.array([transl[0, 0], verts[:, 1].min(), transl[0, 2]], np.float64)
        verts, joints = verts - offset, joints - offset
        joints = demo._mask_nonanatomical_joints(joints[None].copy(), layer.public_joint_names)[0]
        parents = np.asarray(layer.public_rig_view()["joint_parent_ids"])
        columns.append((labels.get(t, t), verts, np.asarray(layer.faces), joints, parents))
        print(f"  {labels.get(t, t):8s} {verts.shape[0]:6d} vertices, {verts[:, 1].max():.2f} m tall")

    # One camera for every column, framed on the union of the bodies (the
    # side-by-side demo's framing), looking at their fronts.
    allv = np.concatenate([c[1] for c in columns])
    lo, hi = allv.min(0), allv.max(0)
    center, span = (lo + hi) / 2, hi - lo
    fov_y, margin = np.pi / 3.0, 1.20
    dist = (max(span[1], span[0]) * 0.5 * margin) / np.tan(fov_y / 2) + span[2] * 0.5
    cam = np.eye(4, dtype=np.float32)
    cam[:3, 3] = center + np.array([0.0, 0.0, dist])

    tiles = []
    for label, verts, faces, joints, parents in columns:
        img = demo.render_mesh_png(verts, faces, None, args.tile, args.tile,
                                   color=demo._MODEL_COLORS[label], joints=joints,
                                   parents=parents, body_alpha=args.body_alpha,
                                   camera_pose=cam, ground=True)
        tiles.append(demo._annotate(img, label))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out_path, optimize=True)
    print(f"wrote {out_path} ({len(tiles) * args.tile}x{args.tile})")


if __name__ == "__main__":
    main()
