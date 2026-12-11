"""Persist hardware overrides used to test the application at startup."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


SETTINGS = Path(__file__).resolve().parents[2] / 'data/settings/hardware-debug.json'


@dataclass(frozen=True)
class Profile:
    cpu_only: bool = False
    vram_gib: float | None = None

    def vram_mib(self, detected_mib):
        if self.cpu_only or not detected_mib:
            return 0
        return detected_mib if self.vram_gib is None else self.vram_gib * 1024


def load():
    try:
        values = json.loads(SETTINGS.read_text(encoding='utf-8'))
        cpu_only, vram = values['cpu_only'], values['vram_gib']
        if type(cpu_only) is bool and (vram is None or (type(vram) in (float, int)
                                                     and vram >= 0 and math.isfinite(vram * 1024.0))):
            return Profile(cpu_only, vram)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return Profile()


def save(cpu_only, value):
    try:
        text = (value or '').strip().replace(',', '.')
        vram = float(text) if text else None
        if vram is not None and (vram < 0 or not math.isfinite(vram * 1024)):
            raise ValueError
    except ValueError:
        raise ValueError('Укажите объём видеопамяти числом от 0 или оставьте поле пустым.') from None

    profile = Profile(cpu_only, vram)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=SETTINGS.parent, delete=False) as pending:
        path = Path(pending.name)
    try:
        path.write_text(json.dumps(asdict(profile)), encoding='utf-8')
        path.replace(SETTINGS)
    finally:
        path.unlink(missing_ok=True)
    return profile


ACTIVE = load()
