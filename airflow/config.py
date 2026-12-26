"""Load and validate a simulation settings file."""
from dataclasses import dataclass, field
from pathlib import Path
import yaml

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}
QUALITY = {  # base cells along the longest model side, surface refinement level
    "coarse": (11, 3),
    "medium": (14, 3),
    "fine": (11, 4),
}
AXES = ("+x", "-x", "+y", "-y", "+z", "-z")


class ConfigError(ValueError):
    pass


@dataclass
class HeatSource:
    name: str
    point: tuple  # model coordinates, metres (after unit scaling)
    radius: float
    power_w: float


@dataclass
class Config:
    model: Path
    units: str = "m"
    front: str = "-x"
    up: str = "+z"
    ground_clearance: float | None = 0.2
    wind_speed: float = 3.0
    wind_from_deg: float = 0.0  # 0 front, 90 right, 180 rear, 270 left
    air_temperature_c: float = 28.0
    heat_sources: list = field(default_factory=list)
    probes: list = field(default_factory=list)
    quality: str = "coarse"
    iterations: int = 1500  # wind cases (steady solver)
    duration_s: float = 20.0  # still-air cases (time-dependent solver)
    cores: int = 1

    def validate(self):
        if self.units not in UNITS:
            raise ConfigError(f"units must be one of {list(UNITS)}")
        if self.quality not in QUALITY:
            raise ConfigError(f"quality must be one of {list(QUALITY)}")
        if self.front not in AXES or self.up not in AXES:
            raise ConfigError(f"front and up must be one of {AXES}")
        if self.front[1] == self.up[1]:
            raise ConfigError("front and up cannot be on the same axis")
        if not 0 <= self.wind_speed <= 40:
            raise ConfigError("wind speed must be between 0 and 40 m/s")
        if not -40 <= self.air_temperature_c <= 60:
            raise ConfigError("air temperature must be between -40 and 60 C")
        if self.iterations < 1 or self.cores < 1:
            raise ConfigError("iterations and cores must be at least 1")
        if not 0 < self.duration_s <= 600:
            raise ConfigError("duration_s must be between 0 and 600")
        names = set()
        for h in self.heat_sources:
            if not h.name.isidentifier() or h.name in names:
                raise ConfigError(f"heat source names must be unique words: {h.name!r}")
            names.add(h.name)
            if len(h.point) != 3 or h.radius <= 0 or h.power_w < 0:
                raise ConfigError(f"heat source {h.name}: need a 3D point, radius > 0, power >= 0")
        return self


def load(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    wind = data.pop("wind", {})
    if "speed" in wind:
        data["wind_speed"] = float(wind["speed"])
    if "from_deg" in wind:
        data["wind_from_deg"] = float(wind["from_deg"])
    sources = [HeatSource(**s) for s in data.pop("heat_sources", [])]
    if "model" not in data:
        raise ConfigError("settings file needs a 'model' entry")
    model = Path(data.pop("model"))
    if not model.is_absolute():
        model = (path.parent / model).resolve()
    try:
        cfg = Config(model=model, heat_sources=sources, **data)
    except TypeError as e:
        raise ConfigError(f"unknown setting: {e}") from None
    return cfg.validate()
