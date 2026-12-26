# Airflow Studio (stage 1: command line)

Airflow and heat around a 3D model using OpenFOAM. You give it an STL or OBJ file and a
settings file; it builds the case, meshes, solves and writes a picture and a summary.

## Run it on a Mac
1. Install Docker Desktop and give it about 6 GB of memory (Settings > Resources).
2. In this folder:

       python3 -m venv .venv && source .venv/bin/activate
       pip install -r requirements.txt
       docker pull opencfd/openfoam-default:2512
       python cli.py examples/wind.yaml -o runs/wind
       python cli.py examples/still_air.yaml -o runs/still

Results: `runs/<name>/slice.png`, `summary.json`, and `case.foam` (open in ParaView).

## Settings
See `examples/wind.yaml`. Heat source points are in the model's own coordinates (metres after
unit scaling) and must have open air within their radius.
`wind.from_deg`: 0 front, 90 right, 180 rear, 270 left. Speed 0 means still air.

## What was tested
- Built and run with OpenFOAM v2412 (conda-forge, Linux), single core.
- **Not tested:** the Docker route, macOS, v2512, parallel runs, your own models.
- `python -m pytest` runs the quick checks (no OpenFOAM needed).
- Avoid Ubuntu's `openfoam` apt package (v1912): the buoyant solver diverged on snapped meshes.

| Sample case | Cells | Result |
|---|---|---|
| Wind 3 m/s, 3000 W | 102k | 2.76 kW of 3 kW leaves the domain (92%); residual targets not fully met |
| Still air, 3000 W | 84k | 20 s simulated; plume rises from the vent gap; peak speed 1.1 m/s |

## Limits to know
- Heat is a **power** put into the air near a point, not a surface temperature. In still air it
  can give unrealistically hot spots (over 200 °C in the sample). Surface temperatures are a later stage.
- Coarse mesh (5 cm at surfaces), no boundary layers, no radiation, no fan, no wheels in the sample.
- Still air: only the top of the domain is open.
- No grid-independence study or comparison with measured data yet (stage 2).

## Next stages
2. Validation (Ahmed body, mesh study)  3. UI  4. 3D result viewer  5. Surface temperatures, fan, radiator
