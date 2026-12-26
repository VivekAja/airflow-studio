"""Write a complete OpenFOAM (openfoam.com flavour) case.
Wind: steady buoyantSimpleFoam. Still air: time-dependent buoyantPimpleFoam."""
import json
import shutil
from pathlib import Path
import numpy as np

from .config import QUALITY
from .geometry import load_model

P0 = 101325.0
CP = 1005.0
CALM = 0.1  # m/s; below this there is no inlet and only the top is open


def _v(p):
    return "(" + " ".join(f"{x:.6g}" for x in p) + ")"


def _write(case, rel, body, cls="dictionary"):
    path = case / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = path.name
    path.write_text(f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n"
                    f"    object {obj};\n}}\n\n{body.strip()}\n")


def domain(cfg, mesh):
    lo, hi = mesh.bounds
    size = hi - lo
    length = max(size[0], size[1])
    calm = cfg.wind_speed < CALM
    up, down = (1.5, 1.5) if calm else (1.5, 3.0)
    dmin = np.array([lo[0] - up * length, lo[1] - 1.2 * length, 0.0])
    dmax = np.array([hi[0] + down * length, hi[1] + 1.2 * length, max(4 * hi[2], 1.5 * length)])
    n_base, level = QUALITY[cfg.quality]
    base = mesh.extents.max() / n_base
    cells = np.ceil((dmax - dmin) / base).astype(int)
    dmax = dmin + cells * base
    return dmin, dmax, cells, base, level


def open_patches(cfg):
    if cfg.wind_speed < CALM:
        return ["top"]
    return ["inlet", "outlet"]


def _field(patches):
    return "\n".join(f"    {name}\n    {{\n        {body}\n    }}" for name, body in patches.items())


def _fields(case, cfg):
    calm = cfg.wind_speed < CALM
    U, T = cfg.wind_speed, cfg.air_temperature_c + 273.15
    k = 1e-3 if calm else max(1.5 * (0.05 * U) ** 2, 1e-4)
    omega = 0.5 if calm else max(k ** 0.5 / (0.09 ** 0.25 * 0.3), 0.1)
    vec = "(0 0 0)" if calm else f"({U:g} 0 0)"

    def inout(val):
        return f"type inletOutlet; inletValue uniform {val}; value uniform {val};"

    def build(name, dims, init, wall, inlet, outlet, side, cls="volScalarField"):
        calm_side = side if name != "p" else inlet
        if calm:
            # open sides drove a false 10+ m/s circulation in testing, so only the top is open
            wall_like = "type slip;" if name == "U" else calm_side
            patches = {p: wall_like for p in ("inlet", "outlet", "left", "right")}
            patches["top"] = outlet
        else:
            patches = {"inlet": inlet, "outlet": outlet, "left": side, "right": side, "top": side}
        patches["ground"] = wall
        patches["car"] = wall
        _write(case, f"0/{name}", f"dimensions {dims};\ninternalField uniform {init};\n"
               f"boundaryField\n{{\n{_field(patches)}\n}}", cls)

    zg, slip = "type zeroGradient;", "type slip;"
    build("U", "[0 1 -1 0 0 0 0]", vec, "type noSlip;",
          f"type fixedValue; value uniform {vec};",
          "type pressureInletOutletVelocity; value uniform (0 0 0);" if calm else inout(vec).replace(f"inletValue uniform {vec}", "inletValue uniform (0 0 0)"),
          slip, "volVectorField")
    build("p_rgh", "[1 -1 -2 0 0 0 0]", f"{P0:g}",
          f"type fixedFluxPressure; value uniform {P0:g};",
          f"type fixedFluxPressure; value uniform {P0:g};",
          f"type prghTotalPressure; p0 uniform {P0:g}; value uniform {P0:g};" if calm
          else f"type fixedValue; value uniform {P0:g};", zg)
    calc = f"type calculated; value uniform {P0:g};"
    build("p", "[1 -1 -2 0 0 0 0]", f"{P0:g}", calc, calc, calc, calc)
    build("T", "[0 0 0 1 0 0 0]", f"{T:g}", zg, f"type fixedValue; value uniform {T:g};", inout(f"{T:g}"), zg)
    build("k", "[0 2 -2 0 0 0 0]", f"{k:g}", f"type kqRWallFunction; value uniform {k:g};",
          f"type fixedValue; value uniform {k:g};", inout(f"{k:g}"), zg)
    build("omega", "[0 0 -1 0 0 0 0]", f"{omega:g}", f"type omegaWallFunction; value uniform {omega:g};",
          f"type fixedValue; value uniform {omega:g};", inout(f"{omega:g}"), zg)
    free = "type calculated; value uniform 0;"
    build("nut", "[0 2 -1 0 0 0 0]", "0", "type nutkWallFunction; value uniform 0;", free, free, free)
    build("alphat", "[1 -1 -1 0 0 0 0]", "0",
          "type compressible::alphatWallFunction; value uniform 0;", free, free, free)


def _constant(case):
    _write(case, "constant/g", "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);", "uniformDimensionedVectorField")
    _write(case, "constant/radiationProperties", "radiationModel none;")
    _write(case, "constant/turbulenceProperties",
           "simulationType RAS;\nRAS\n{\n    RASModel kOmegaSST;\n    turbulence on;\n    printCoeffs on;\n}")
    _write(case, "constant/thermophysicalProperties", """
thermoType
{
    type heRhoThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleEnthalpy;
}
mixture
{
    specie { molWeight 28.96; }
    thermodynamics { Cp 1005; Hf 0; }
    transport { mu 1.85e-05; Pr 0.71; }
}""")


def _mesh_dicts(case, cfg, mesh):
    dmin, dmax, n, base, level = domain(cfg, mesh)
    x0, y0, z0 = dmin
    x1, y1, z1 = dmax
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = {"inlet": "0 4 7 3", "outlet": "1 2 6 5", "left": "0 1 5 4",
             "right": "3 7 6 2", "ground": "0 3 2 1", "top": "4 5 6 7"}
    boundary = "\n".join(f"    {p} {{ type {'wall' if p == 'ground' else 'patch'}; faces (({f})); }}"
                         for p, f in faces.items())
    _write(case, "system/blockMeshDict", f"""
scale 1;
vertices
(
{chr(10).join('    ' + _v(p) for p in verts)}
);
blocks ( hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1) );
edges ();
boundary
(
{boundary}
);""")
    _write(case, "system/surfaceFeatureExtractDict", """
car.stl
{
    extractionMethod extractFromSurface;
    includedAngle 150;
    extractFromSurfaceCoeffs { includedAngle 150; }
    writeObj no;
}""")
    lo, hi = mesh.bounds
    pad = 0.12 * mesh.extents.max()
    near_lo = np.maximum(lo - pad, [dmin[0], dmin[1], 0])
    near_hi = hi + pad
    near_hi[0] += 0 if cfg.wind_speed < CALM else 3 * pad  # wake
    under_hi = [hi[0], hi[1], lo[2] + 0.02]
    outside = [lo[0] - 0.731 * pad - 0.3 * base, 0.0137, hi[2] + 1.371 * pad]
    features = level
    _write(case, "system/snappyHexMeshDict", f"""
castellatedMesh true;
snap true;
addLayers false;
geometry
{{
    car.stl {{ type triSurfaceMesh; name car; }}
    nearBox {{ type searchableBox; min {_v(near_lo)}; max {_v(near_hi)}; }}
    underBox {{ type searchableBox; min {_v([lo[0], lo[1], 0])}; max {_v(under_hi)}; }}
}}
castellatedMeshControls
{{
    maxLocalCells 2000000;
    maxGlobalCells 3000000;
    minRefinementCells 0;
    nCellsBetweenLevels 2;
    features ( {{ file "car.eMesh"; level {features}; }} );
    refinementSurfaces {{ car {{ level ({level} {level}); patchInfo {{ type wall; }} }} }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        nearBox  {{ mode inside; levels ((1e15 {level - 1})); }}
        underBox {{ mode inside; levels ((1e15 {level})); }}
    }}
    locationInMesh {_v(outside)};
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 50;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes true;
    layers {{}}
    expansionRatio 1.2;
    finalLayerThickness 0.3;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle 90;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 75; }}
}}
writeFlags ();
mergeTolerance 1e-6;""")
    return dmin, dmax, n, base, level


def _system(case, cfg, sources_solver):
    T = cfg.air_temperature_c + 273.15
    calm = cfg.wind_speed < CALM
    if calm:  # still air never settles to one steady picture, so march in time
        control = f"""
application buoyantPimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {cfg.duration_s:g};
deltaT 0.002;
adjustTimeStep yes;
maxCo 1.0;
maxDeltaT 0.05;
writeControl adjustableRunTime;
writeInterval {cfg.duration_s / 4:g};"""
    else:
        control = f"""
application buoyantSimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {cfg.iterations};
deltaT 1;
writeControl timeStep;
writeInterval {max(1, min(100, cfg.iterations // 2))};"""
    _write(case, "system/controlDict", control + """
purgeWrite 2;
writeFormat ascii;
writePrecision 8;
runTimeModifiable true;""")
    _write(case, "system/fvSchemes", f"""
ddtSchemes {{ default {"Euler" if calm else "steadyState"}; }}
gradSchemes {{ default Gauss linear; limited cellLimited Gauss linear 1; }}
divSchemes
{{
    default none;
    div(phi,U) bounded Gauss linearUpwind limited;
    div(phi,h) bounded Gauss linearUpwind limited;
    div(phi,K) bounded Gauss upwind;
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear limited corrected 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.5; }}
wallDist {{ method meshWave; }}""")
    if calm:
        solution = f"""
solvers
{{
    "(rho|rhoFinal)" {{ solver diagonal; }}
    "(p_rgh|p_rghFinal)" {{ solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01; }}
    "(U|h|k|omega)(Final)?" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.05; }}
}}
PIMPLE
{{
    momentumPredictor yes;
    nOuterCorrectors 1;
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue {P0:g};
}}
relaxationFactors {{ equations {{ ".*" 1; }} }}"""
    else:
        solution = f"""
solvers
{{
    p_rgh {{ solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01; }}
    "(U|h|k|omega)" {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0.1; }}
}}
SIMPLE
{{
    momentumPredictor yes;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue {P0:g};
    residualControl {{ p_rgh 5e-4; U 5e-4; h 5e-4; "(k|omega)" 1e-3; }}
}}
relaxationFactors
{{
    fields {{ rho 1.0; p_rgh 0.7; }}
    equations {{ U 0.3; h 0.5; "(k|omega)" 0.5; }}
}}"""
    _write(case, "system/fvSolution", solution)
    options = [f"""
limitT
{{
    type limitTemperature;
    active true;
    limitTemperatureCoeffs {{ selectionMode all; min {T - 30:g}; max 1500; }}
}}"""]
    actions = []
    for s, p in sources_solver:
        options.append(f"""
heat_{s.name}
{{
    type scalarSemiImplicitSource;
    active true;
    scalarSemiImplicitSourceCoeffs
    {{
        selectionMode cellSet;
        cellSet heat_{s.name};
        volumeMode absolute;
        injectionRateSuSp {{ h ({s.power_w:g} 0); }}
    }}
}}""")
        actions.append(f"    {{ name heat_{s.name}; type cellSet; action new; source sphereToCell; "
                       f"sourceInfo {{ centre {_v(p)}; radius {s.radius:g}; }} }}")
    _write(case, "system/fvOptions", "\n".join(options))
    _write(case, "system/topoSetDict", "actions\n(\n" + "\n".join(actions) + "\n);")
    _write(case, "system/decomposeParDict", f"numberOfSubdomains {cfg.cores};\nmethod simple;\n"
           f"simpleCoeffs {{ n ({cfg.cores} 1 1); delta 0.001; }}")


def build(cfg, case_dir):
    """Create the case folder and return a description of what was set up."""
    case = Path(case_dir)
    if case.exists():
        if not (case / "study.json").exists() and any(case.iterdir()):
            raise ValueError(f"{case} exists and was not created by this tool; choose another folder")
        shutil.rmtree(case)
    model = load_model(cfg)
    (case / "constant/triSurface").mkdir(parents=True)
    model.mesh.export(case / "constant/triSurface/car.stl", file_type="stl_ascii")
    points = [model.to_solver(s.point)[0] for s in cfg.heat_sources]
    dmin, dmax, n, base, level = _mesh_dicts(case, cfg, model.mesh)
    for s, p in zip(cfg.heat_sources, points):
        if np.any(p < dmin) or np.any(p > dmax):
            raise ValueError(f"heat source {s.name} is outside the domain; points use model coordinates")
    _fields(case, cfg)
    _constant(case)
    _system(case, cfg, list(zip(cfg.heat_sources, points)))
    (case / "case.foam").touch()
    info = {
        "wind_speed": cfg.wind_speed, "wind_from_deg": cfg.wind_from_deg,
        "air_temperature_c": cfg.air_temperature_c, "quality": cfg.quality,
        "surface_cell_m": float(base / 2 ** level),
        "solver": "buoyantPimpleFoam" if cfg.wind_speed < CALM else "buoyantSimpleFoam", "open_patches": open_patches(cfg),
        "matrix": model.matrix.tolist(), "warnings": model.warnings,
        "heat_sources": [{"name": s.name, "power_w": s.power_w, "radius": s.radius,
                          "solver_point": p.tolist()} for s, p in zip(cfg.heat_sources, points)],
        "probes": [{"model": list(q), "solver": model.to_solver(q)[0].tolist()} for q in cfg.probes],
    }
    (case / "study.json").write_text(json.dumps(info, indent=2))
    return info
