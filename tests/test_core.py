"""Fast tests: no OpenFOAM needed."""
import numpy as np
import pytest
import trimesh

from airflow import case, config, geometry, results


@pytest.fixture
def model(tmp_path):
    # a wedge-shaped "car": the nose (-x) is marked by a small bump
    body = trimesh.creation.box(extents=(4, 2, 1))
    path = tmp_path / "m.stl"
    body.export(path)
    return path


@pytest.mark.parametrize("from_deg,face", [
    (0, (-2, 0, 0)),    # front faces the wind
    (90, (0, 1, 0)),    # right side (+y for a car whose nose is -x)
    (180, (2, 0, 0)),   # rear
    (270, (0, -1, 0)),  # left side
])
def test_wind_direction_turns_the_right_face_upwind(model, from_deg, face):
    m = geometry.load_model(config.Config(model=model, wind_from_deg=from_deg))
    centre, side = m.to_solver([(0, 0, 0), face])
    direction = (side - centre) / np.linalg.norm(side - centre)
    assert np.allclose(direction, (-1, 0, 0), atol=1e-6)  # wind blows towards +x


def test_ground_clearance(model):
    m = geometry.load_model(config.Config(model=model, ground_clearance=0.3))
    assert m.mesh.bounds[0][2] == pytest.approx(0.3)


@pytest.mark.parametrize("speed,app", [(3.0, "buoyantSimpleFoam"), (0.0, "buoyantPimpleFoam")])
def test_case_is_written(model, tmp_path, speed, app):
    cfg = config.Config(model=model, wind_speed=speed,
                        heat_sources=[config.HeatSource("engine", (0, 0, 0.7), 0.2, 500)]).validate()
    info = case.build(cfg, tmp_path / "run")
    assert info["solver"] == app
    for rel in ("0/U", "0/T", "0/p_rgh", "system/controlDict", "system/snappyHexMeshDict",
                "system/fvOptions", "constant/triSurface/car.stl"):
        assert (tmp_path / "run" / rel).is_file()


def test_refuses_to_delete_a_foreign_folder(model, tmp_path):
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "thesis.txt").write_text("x")
    with pytest.raises(ValueError):
        case.build(config.Config(model=model), tmp_path / "keep")
    assert (tmp_path / "keep" / "thesis.txt").exists()


def test_bad_settings_are_rejected(model):
    with pytest.raises(config.ConfigError):
        config.Config(model=model, wind_speed=-1).validate()
    with pytest.raises(config.ConfigError):
        config.Config(model=model, front="+z", up="+z").validate()


def test_patch_values_are_parsed(tmp_path):
    f = tmp_path / "T"
    f.write_text("internalField uniform 0;\nboundaryField\n{\n    inlet\n    {\n        type fixedValue;\n"
                 "        value uniform 300;\n    }\n    outlet\n    {\n        type inletOutlet;\n"
                 "        value nonuniform List<scalar> \n3\n(\n1\n2\n3\n)\n;\n    }\n}\n")
    assert list(results._patch_values(f, "inlet", 2)) == [300, 300]
    assert list(results._patch_values(f, "outlet", 3)) == [1, 2, 3]
