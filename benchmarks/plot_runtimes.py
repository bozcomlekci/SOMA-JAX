"""Plot forward-pass runtimes (median, 95% CI) for SOMA-X vs SOMA-JAX.

Reads ``bench_forward_pass.py`` results and writes PDF + PNG figures styled
with the tueplots CVPR preset:

* ``python benchmarks/plot_runtimes.py`` — the RTX 5080 figure:
  ``results/runtime.json`` -> ``figures/runtimes.{pdf,png}``.
* ``python benchmarks/plot_runtimes.py --preset cpu`` — the CPU figures:
  ``results/runtime_cpu.json`` + ``results/runtime_cpu_dense.json`` ->
  ``figures/runtimes_cpu.{pdf,png}`` and ``figures/runtimes_cpu_breakdown.{pdf,png}``.

The runtime figure has two panels:

* **Left** — total-forward latency vs batch size.
* **Right** — throughput in meshes/sec vs batch size.

The CPU breakdown figure splits the same forward into its two parts: the
skeleton fit (``prepare_identity`` on both sides) and the rest, FK + LBS
(the full forward minus the skeleton fit).

Every axis is log-scaled; lines are medians, bands their 95% CI.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tueplots import bundles


REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "benchmarks" / "results"
FIGURES_DIR = REPO / "benchmarks" / "figures"


# Series labels + colors chosen so the RELATIONSHIPS read off the legend:
#   * The four setups differ only in the per-identity "skeleton fit" (mapping a
#     body shape to its posed joints).
#   * "full fit" = SOMA-X's RBF + 2-stage-Kabsch solve. The two SOMA-JAX
#     full-fit rows are the SAME JAX pipeline and differ ONLY in the per-joint
#     covariance -> rotation step: pure JAX runs upstream's "auto" solve
#     (Newton-Schulz, Kabsch SVD fallback); the hybrid hands it to a Warp svd3
#     Kabsch kernel. Same hue (teal): they are alternatives.
#   * "linear fit" swaps the whole solve for a cheaper, approximate linear
#     regressor (no rotation solve) — a different method, so its own colour.
#   * SOMA-X (the original, whole forward in PyTorch + NVIDIA Warp) is the
#     black reference. Its "Warp" is the entire GPU backend, NOT the same thing
#     as the hybrid's single Warp svd3 kernel — the colour keeps them separate.
#     On CPU its dense PyTorch fallback (no Warp) is the same model in grey.
_LABELS = {
    "soma_x":          "SOMA-X (PyTorch + Warp)",
    "soma_x_dense":    "SOMA-X · PyTorch (dense LBS)",
    "soma_jax_st":     "SOMA-JAX · full fit (pure JAX)",
    "soma_jax_hybrid": "SOMA-JAX · full fit (JAX + Warp svd3)",
    "soma_jax_linear": "SOMA-JAX · linear fit (approx.)",
    "soma_jax":        "SOMA-JAX · linear fit (approx.)",   # legacy key
}
_COLORS = {
    "soma_x":          "#000000",  # BLACK   — the original/reference, set apart
    "soma_x_dense":    "#6b7280",  # grey    — the same model, dense PyTorch LBS (dashed ■)
    # The SOMA-JAX family looks alike (one cool palette) and is colorblind-safe
    # (validated: teal↔indigo ΔE 20.6 CVD / 24.8 normal, contrast ≥3:1). The two
    # full-fit rows are the SAME pipeline → the SAME teal, told apart by line
    # style (solid vs dashed + ×), not colour.
    "soma_jax_st":     "#0d9488",  # teal    — full fit, pure JAX         (solid)
    "soma_jax_hybrid": "#0d9488",  # teal    — full fit, JAX + Warp svd3  (dashed ×)
    "soma_jax_linear": "#4f46b8",  # indigo  — linear approximation
    "soma_jax":        "#4f46b8",
}
# Per-series line style: the Warp full-fit is dashed with × markers so it is
# distinct from the (same-colour) pure-JAX full-fit; SOMA-X's dense fallback is
# dashed with squares next to its solid black Warp line.
_STYLE = {"soma_jax_hybrid": dict(ls="--", marker="x", markersize=4),
          "soma_x_dense": dict(ls="--", marker="s", markersize=2.6)}
_DEFAULT_STYLE = dict(ls="-", marker="o", markersize=3)
# Legend order: SOMA-X first, then the SOMA-JAX family.
_ORDER = ("soma_x", "soma_x_dense", "soma_jax_st", "soma_jax_hybrid", "soma_jax_linear", "soma_jax")
# One-line key printed under the title so "full/linear" and "svd3" aren't jargon.
_KEY = ("skeleton fit: full = SOMA-X's RBF + Kabsch solve; pure JAX runs upstream's rotation "
        "method, Warp svd3 a plain-Kabsch kernel   ·   linear = cheaper approximation")

_PRESETS = {
    # The committed RTX 5080 figure; the plain invocation reproduces it.
    "gpu": dict(
        inputs=("runtime.json",), output="runtimes",
        title="SOMA forward pass on RTX 5080",
        ci="median, 95% CI < 1%",
        setup=("mid-LOD SOMA mesh: 18056 verts, 78 joints   ·   LBS-only   ·   "
               "median over sustained-clock-warmed samples"),
        labels={}),
    # The CPU spot-check (benchmarks/README.md, "Runtime on CPU").
    "cpu": dict(
        inputs=("runtime_cpu.json", "runtime_cpu_dense.json"), output="runtimes_cpu",
        title="SOMA forward pass on CPU",
        ci="median, 95% CI",
        setup=("mid-LOD SOMA mesh: 18056 verts, 78 joints   ·   LBS-only, matched float32   ·   "
               "median of ≥10 samples per point"),
        labels={"soma_x": "SOMA-X · PyTorch + Warp CPU kernels"}),
}


def _se(samples) -> float:
    """Standard error of the median, ≈ 1.25·std/√n."""
    s = np.asarray(samples)
    return 1.2533 * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0


def _collect(results: dict) -> dict[str, dict[str, np.ndarray]]:
    """Pull batch / median / 95%-CI arrays out of the JSON for each backend.

    The value is the MEDIAN; the band is its 95% confidence interval
    (median ± 1.96·SE, SE ≈ 1.25·std/√n). That is the uncertainty of the
    *reported number* — it is <1% on the GPU, so the band is a hairline there.
    (The larger per-call spread is clock jitter, a property of a single call,
    not measurement error.)"""
    out: dict[str, dict[str, np.ndarray]] = {}
    for r in results["results"]:
        rows = r["rows"]
        batch = np.asarray([row["batch"] for row in rows])
        med = np.asarray([row["total"]["median_ms"] for row in rows])
        se = np.asarray([_se(row["total"]["samples_ms"]) for row in rows])
        lo, hi = med - 1.96 * se, med + 1.96 * se
        mps = batch * 1000.0 / med
        out[r["backend"]] = {
            "batch": batch, "med_ms": med, "med_ms_lo": lo, "med_ms_hi": hi,
            "mps": mps, "mps_lo": batch * 1000.0 / hi, "mps_hi": batch * 1000.0 / lo,
        }
    return out


def _collect_split(results: dict) -> dict[str, dict[str, np.ndarray]]:
    """Per backend: the skeleton fit (the ``skel`` timing, ``prepare_identity``)
    and the rest of the forward (FK + LBS = total − skeleton fit), as medians
    with 95% CI bands. The rest's SE combines the two SEs in quadrature, and its
    band is floored at a tenth of the median so it stays drawable on a log axis."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for r in results["results"]:
        rows = r["rows"]
        skel = np.asarray([row["skel"]["median_ms"] for row in rows])
        skel_se = np.asarray([_se(row["skel"]["samples_ms"]) for row in rows])
        total = np.asarray([row["total"]["median_ms"] for row in rows])
        total_se = np.asarray([_se(row["total"]["samples_ms"]) for row in rows])
        rest, rest_se = total - skel, np.hypot(total_se, skel_se)
        out[r["backend"]] = {
            "batch": np.asarray([row["batch"] for row in rows]),
            "skel": skel, "skel_lo": skel - 1.96 * skel_se, "skel_hi": skel + 1.96 * skel_se,
            "rest": rest, "rest_lo": np.maximum(rest - 1.96 * rest_se, 0.1 * rest),
            "rest_hi": rest + 1.96 * rest_se,
        }
    return out


def _load(paths: list[Path]) -> dict:
    """Merge result files: their ``results`` blocks, in legend order, plus each
    file's ``env`` provenance (merged files nest it per part)."""
    blocks, envs = [], []
    for path in paths:
        if not path.exists():
            sys.exit(f"missing {path}; run benchmarks/run_runtime.sh first")
        with open(path) as f:
            payload = json.load(f)
        blocks += payload["results"]
        env = payload.get("env") or {}
        envs += list(env.values()) if all(isinstance(v, dict) for v in env.values()) else [env]
    rank = {be: i for i, be in enumerate(_ORDER)}
    blocks.sort(key=lambda b: rank.get(b["backend"], len(rank)))
    return {"results": blocks, "env": [e for e in envs if e]}


def _cpu_title(results: dict, base: str) -> str:
    """``base`` plus the CPU the numbers came from, read from their ``env``."""
    env = next((e for e in results["env"] if e.get("cpu")), None)
    if env is None:
        return base
    cpu = re.sub(r"\((R|TM)\)|\bProcessor\b|\bCPU\b", "", env["cpu"])
    cpu = re.sub(r"\s+", " ", cpu).strip()
    # cpu_count is os.cpu_count(): logical CPUs, not cores. Results that also
    # record cpu_cores (physical) get both; older ones only the logical count.
    logical, cores = env.get("cpu_count"), env.get("cpu_cores")
    if cores and logical and cores != logical:
        count = f"{cores} cores, {logical} threads"
    elif cores or logical:
        count = f"{cores} cores" if cores else f"{logical} logical CPUs"
    else:
        count = "? cores"
    return f"{base} ({cpu}, {count}, no GPU)"


def _cpu_key(results: dict) -> str:
    """The CPU footnote's second line, from what the files actually contain."""
    parts = ["Warp = SOMA-X's own Warp kernels, run on the CPU"]
    dense = next((b for b in results["results"] if b["backend"] == "soma_x_dense"), None)
    if dense and dense["rows"]:
        last = dense["rows"][-1]
        parts.append(f"dense LBS measured to B={last['batch']} "
                     f"({last['total']['median_ms'] / 1000.0:.1f} s per forward)")
    parts.append("the JAX + Warp svd3 hybrid is CUDA-only, so not shown")
    return "   ·   ".join(parts)


def _rc() -> dict:
    # tueplots CVPR preset for fonts + spacing. CVPR's default aspect is too
    # short for two panels with a header; bump the height ratio so the
    # suptitle has room and tick labels aren't clipped.
    rc = bundles.cvpr2024(usetex=False, nrows=1, ncols=2)
    # CVPR locks the figure to a single column width (~3.25"); for two
    # side-by-side log panels with a suptitle that's too tight. Widen to
    # full-page width (7") and bump the height to match the new aspect.
    rc["figure.figsize"] = (7.0, 4.2)    # room for a top legend row + 2-line footnote
    rc["figure.constrained_layout.use"] = True
    rc["figure.constrained_layout.h_pad"] = 0.06
    # Times clones where Times itself is not installed (Liberation Serif is
    # metric-compatible with Times New Roman); a no-op where it is.
    rc["font.serif"] = list(rc.get("font.serif", [])) + ["Liberation Serif", "DejaVu Serif"]
    return rc


def _two_panels(series, labels, panels, title, footnote, stem: Path) -> None:
    """One figure: two log-log panels over batch size with a shared legend row.

    ``series``: backend -> arrays; ``panels``: two ``(key, ylabel, title)``
    triples, where ``key`` names the median array and ``key_lo``/``key_hi``
    its band."""
    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, 2)
        # Reserve top band (suptitle + legend) and bottom band (2-line footnote)
        # so the legend sits OUTSIDE the panels and never overlaps the curves.
        fig.get_layout_engine().set(rect=(0.0, 0.11, 1.0, 0.78))
        for ax, (key, ylabel, panel_title) in zip(axes, panels):
            for be, d in series.items():
                ax.plot(d["batch"], d[key], color=_COLORS[be], label=labels[be],
                        **_STYLE.get(be, _DEFAULT_STYLE))
                ax.fill_between(d["batch"], d[key + "_lo"], d[key + "_hi"],
                                color=_COLORS[be], alpha=0.3, linewidth=0)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("Batch size")
            ax.set_ylabel(ylabel)
            ax.set_title(panel_title)
            ax.grid(True, which="both", linewidth=0.3, alpha=0.4)
        handles, legend_labels = axes[0].get_legend_handles_labels()

        # Legend OUTSIDE the panels, in a horizontal row under the title.
        fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.905),
                   ncol=4, frameon=False, fontsize=6.5, columnspacing=1.1,
                   handletextpad=0.4)
        fig.suptitle(title, fontsize=8)
        fig.text(0.5, 0.015, footnote, ha="center", va="bottom",
                 fontsize=5.4, color="0.30", linespacing=1.6)

        stem.parent.mkdir(parents=True, exist_ok=True)
        for suffix, kw in ((".pdf", {}), (".png", dict(dpi=220))):
            out = stem.with_name(stem.name + suffix)
            fig.savefig(out, **kw)
            print(f"wrote {out}")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", choices=sorted(_PRESETS), default="gpu",
                    help="'gpu' = the RTX 5080 figure (default); 'cpu' = the CPU figures, "
                         "runtime plus the skeleton-fit / FK + LBS breakdown")
    ap.add_argument("--input", nargs="+", type=Path,
                    help="result JSON(s) to plot, merged (default: the preset's)")
    ap.add_argument("--output", type=Path,
                    help="output path without suffix; .pdf and .png are written "
                         "(default: the preset's, under benchmarks/figures/)")
    args = ap.parse_args()
    preset = _PRESETS[args.preset]
    results = _load(args.input or [RESULTS_DIR / name for name in preset["inputs"]])
    stem = args.output or FIGURES_DIR / preset["output"]
    labels = {**_LABELS, **preset["labels"]}

    if args.preset == "cpu":
        title, key = _cpu_title(results, preset["title"]), _cpu_key(results)
    else:
        title, key = preset["title"], _KEY
    ci = preset["ci"]
    _two_panels(_collect(results), labels,
                [("med_ms", "Forward-pass time (ms)", f"Per-forward time ({ci})"),
                 ("mps", "Throughput (meshes/sec)", f"Throughput ({ci})")],
                title, preset["setup"] + "\n" + key, stem)

    if args.preset == "cpu":
        _two_panels(_collect_split(results), labels,
                    [("skel", "Time (ms)", f"Skeleton fit: prepare_identity ({ci})"),
                     ("rest", "Time (ms)", f"FK + LBS: forward − skeleton fit ({ci})")],
                    title.replace("SOMA forward pass", "Where the SOMA forward's time goes", 1),
                    "prepare_identity = identity blend + SkeletonTransfer fit + rebind "
                    "precompute, the same work on both sides   ·   FK + LBS = full forward − "
                    "skeleton fit, its SE combining both\n" + key,
                    stem.with_name(stem.name + "_breakdown"))


if __name__ == "__main__":
    main()
