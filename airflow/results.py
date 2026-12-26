"""Turn a finished case into a summary, a heat balance and a picture."""
import json
import re
from pathlib import Path
import numpy as np

from .case import CP


def _patch_values(path, patch, faces):
    """Values of one boundary patch from an ascii OpenFOAM field file."""
    text = path.read_text()
    text = text[text.index("boundaryField"):]
    block = re.search(rf"^\s*{patch}\s*\{{(.*?)^\s*\}}", text, re.M | re.S).group(1)
    m = re.search(r"^\s*value\s+uniform\s+([^;\s]+)\s*;", block, re.M)
    if m:
        return np.full(faces, float(m.group(1)))
    m = re.search(r"^\s*value\s+nonuniform\s+List<scalar>\s*\d+\s*\(([^)]*)\)", block, re.M)
    if not m:
        raise ValueError(f"cannot read patch {patch} in {path}")
    return np.array(m.group(1).split(), dtype=float)


def _times(case):
    found = []
    for d in case.iterdir():
        try:
            t = float(d.name)
        except ValueError:
            continue
        if d.is_dir() and t > 0:
            found.append((t, d))
    return [d for _, d in sorted(found)]


def heat_balance(case, info, power_in):
    """Heat carried out through the open boundaries compared with heat put in.
    Walls are adiabatic, so in a settled solution the two should match."""
    ambient = info["air_temperature_c"] + 273.15
    boundary = (case / "constant/polyMesh/boundary").read_text()
    faces = {p: int(re.search(rf"^\s*{p}\s*\{{.*?nFaces\s+(\d+)", boundary, re.M | re.S).group(1))
             for p in info["open_patches"]}
    totals = []
    for time in _times(case)[-2:]:
        total = 0.0
        for p, n in faces.items():
            flux = _patch_values(time / "phi", p, n)  # kg/s, positive = leaving
            temp = _patch_values(time / "T", p, n)
            total += CP * float(np.sum(flux * (temp - ambient)))
        totals.append(total)
    return {"power_in_w": power_in, "heat_out_w": totals[-1],
            "change_since_previous_save_w": totals[-1] - totals[0]}


def convergence(case, app):
    text = (case / f"log.{app}").read_text(errors="replace")
    last = text.split("\nTime = ")[-1]
    res = {}
    for name, value in re.findall(r"Solving for (\w+), Initial residual = ([\d.e+-]+)", last):
        res.setdefault(name, float(value))
    end = float(re.findall(r"^Time = ([\d.e+-]+)", text, re.M)[-1])
    if app == "buoyantPimpleFoam":
        return {"type": "time-dependent", "simulated_seconds": end, "final_residuals": res}
    return {"type": "steady", "iterations": int(end),
            "converged": "SIMPLE solution converged" in text, "final_residuals": res}


def read(case):
    import pyvista as pv
    reader = pv.OpenFOAMReader(str(case / "case.foam"))
    reader.set_active_time_value(reader.time_values[-1])
    return reader.read()["internalMesh"]


def picture(case, info, mesh, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    import trimesh

    car = trimesh.load(case / "constant/triSurface/car.stl")
    src = info["heat_sources"]
    y = src[0]["solver_point"][1] + 1e-3 if src else 1e-3
    lo, hi = car.bounds
    pad = 0.35 * car.extents.max()
    x = np.linspace(lo[0] - pad, hi[0] + pad, 560)
    z = np.linspace(0.005, hi[2] + pad, 240)
    X, Z = np.meshgrid(x, z)
    pts = pv.PolyData(np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()]))
    s = pts.sample(mesh)
    ok = s["vtkValidPointMask"].astype(bool).reshape(X.shape)
    T = np.ma.array(s["T"].reshape(X.shape) - 273.15, mask=~ok)
    U = np.where(ok[..., None], s["U"].reshape(*X.shape, 3), 0)
    speed = np.ma.array(np.linalg.norm(U, axis=2), mask=~ok)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    ambient = info["air_temperature_c"]
    top = max(float(np.percentile(T.compressed(), 99.5)), ambient + 5)
    panels = [(T, "inferno", ambient, top, "Air temperature (°C)"),
              (speed, "viridis", 0, max(float(np.percentile(speed.compressed(), 99)), 0.5), "Air speed (m/s)")]
    for ax, (data, cmap, vmin, vmax, title) in zip(axes, panels):
        ax.set_facecolor("#777")
        im = ax.pcolormesh(X, Z, data, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.streamplot(x, z, U[..., 0], U[..., 2], color="white", linewidth=0.6, density=1.6, arrowsize=0.7)
        ax.set(title=title, aspect="equal", xlim=(x[0], x[-1]), ylim=(0, z[-1]), ylabel="height (m)")
        for h in src:
            p = h["solver_point"]
            ax.plot(p[0], p[2], "o", mfc="none", mec="cyan", ms=10, mew=1.5)
        fig.colorbar(im, ax=ax, shrink=0.9)
    axes[1].set_xlabel("distance along the wind (m); wind blows left to right")
    fig.savefig(out, dpi=130)
    plt.close(fig)


def report(case_dir, mesh_info):
    case = Path(case_dir)
    info = json.loads((case / "study.json").read_text())
    mesh = read(case)
    T = mesh.cell_data["T"] - 273.15
    summary = {
        "mesh": mesh_info,
        "solver": convergence(case, info["solver"]),
        "max_air_temperature_c": float(T.max()),
        "max_air_speed_ms": float(np.linalg.norm(mesh.cell_data["U"], axis=1).max()),
        "heat_sources": {}, "probes": [], "warnings": list(info["warnings"]),
    }
    centres = mesh.cell_centers().points
    for h in info["heat_sources"]:
        near = np.linalg.norm(centres - h["solver_point"], axis=1) <= h["radius"]
        if near.any():
            summary["heat_sources"][h["name"]] = {"mean_air_temperature_c": float(T[near].mean())}
    if info["probes"]:
        import pyvista as pv
        s = pv.PolyData(np.array([p["solver"] for p in info["probes"]])).sample(mesh)
        for i, p in enumerate(info["probes"]):
            valid = bool(s["vtkValidPointMask"][i])
            summary["probes"].append({
                "point": p["model"], "in_air": valid,
                "temperature_c": float(s["T"][i] - 273.15) if valid else None,
                "speed_ms": float(np.linalg.norm(s["U"][i])) if valid else None})
    if info["solver"] == "buoyantSimpleFoam":
        power = sum(h["power_w"] for h in info["heat_sources"])
        hb = summary["heat_balance"] = heat_balance(case, info, power)
        if hb["power_in_w"] and abs(hb["heat_out_w"] - hb["power_in_w"]) > 0.15 * hb["power_in_w"]:
            summary["warnings"].append("heat balance is off by more than 15%: not settled, run more iterations")
        if not summary["solver"]["converged"]:
            summary["warnings"].append("residual targets not reached: check the heat balance before trusting values")
    else:
        summary["warnings"].append("still air: the picture is a snapshot in time and heat is still building up")
    if mesh_info["failed_mesh_checks"]:
        summary["warnings"].append("checkMesh reported problems, see log.checkMesh")
    picture(case, info, mesh, case / "slice.png")
    (case / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
