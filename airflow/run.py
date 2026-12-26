"""Run the OpenFOAM tools, either installed locally or through Docker."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

IMAGE = os.environ.get("OPENFOAM_IMAGE", "opencfd/openfoam-default:2512")


class RunError(RuntimeError):
    pass


def backend(choice="auto"):
    if choice != "auto":
        return choice
    found = shutil.which("buoyantSimpleFoam")
    # Ubuntu's own `openfoam` apt package (v1912) is skipped: in testing, its buoyant
    # solver diverged on every snapped mesh, while v2412 ran the same case cleanly.
    if found and not found.startswith("/usr/bin/"):
        return "local"
    if shutil.which("docker"):
        return "docker"
    raise RunError("OpenFOAM not found. Install Docker Desktop (Mac) or OpenFOAM.")


def _command(mode, case, args):
    if mode == "local":
        return args
    line = "source /usr/lib/openfoam/openfoam*/etc/bashrc; " + " ".join(args)
    return ["docker", "run", "--rm", "-v", f"{case.resolve()}:/case", "-w", "/case",
            "-e", "OMPI_ALLOW_RUN_AS_ROOT=1", "-e", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1",
            "--entrypoint", "bash", IMAGE, "-c", line]


def step(mode, case, name, args, log=print):
    log(f"  {name} ...")
    logfile = case / f"log.{name}"
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    with logfile.open("w") as out:
        code = subprocess.run(_command(mode, case, args), cwd=case, env=env,
                              stdout=out, stderr=subprocess.STDOUT).returncode
    text = logfile.read_text(errors="replace")
    if code != 0 or "FOAM FATAL" in text:
        tail = "\n".join(text.strip().splitlines()[-25:])
        raise RunError(f"{name} failed, see {logfile}\n{tail}")
    return text


def mesh(case, mode, log=print):
    case = Path(case)
    step(mode, case, "blockMesh", ["blockMesh"], log)
    step(mode, case, "surfaceFeatureExtract", ["surfaceFeatureExtract"], log)
    step(mode, case, "snappyHexMesh", ["snappyHexMesh", "-overwrite"], log)
    check = step(mode, case, "checkMesh", ["checkMesh"], log)
    cells = int(re.search(r"^\s*cells:\s+(\d+)", check, re.M).group(1))
    failed = re.search(r"Failed (\d+) mesh checks", check)
    out = {"cells": cells, "failed_mesh_checks": int(failed.group(1)) if failed else 0, "heat_cells": {}}
    if "cellSet" in (case / "system/topoSetDict").read_text():
        topo = step(mode, case, "topoSet", ["topoSet"], log)
        for name, count in re.findall(r"cellSet heat_(\w+) now size (\d+)", topo):
            out["heat_cells"][name] = int(count)
        empty = [n for n, c in out["heat_cells"].items() if c == 0]
        if empty:
            raise RunError(f"heat source(s) {empty} contain no air cells: move the point "
                           "into open air next to the part, or increase the radius")
    return out


def solve(case, mode, cores=1, log=print):
    case = Path(case)
    app = json.loads((case / "study.json").read_text())["solver"]
    if cores > 1:
        step(mode, case, "decomposePar", ["decomposePar", "-force"], log)
        step(mode, case, app, ["mpirun", "-np", str(cores), app, "-parallel"], log)
        step(mode, case, "reconstructPar", ["reconstructPar"], log)
    else:
        step(mode, case, app, [app], log)
