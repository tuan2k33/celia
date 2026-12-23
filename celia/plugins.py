import hashlib, importlib.util, sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Rejected(Exception):
    """An output raises this when the receiver refuses this event and would refuse it again; anything else is retried for ever."""


def load(directory, kind):
    """-> modules by file name, problems; each file defines `Params` and the class `kind`"""
    directory, modules, problems = Path(directory).resolve(), {}, []
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        name = f"celia_plugin_{hashlib.sha1(str(directory).encode()).hexdigest()[:8]}_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            assert issubclass(module.Params, Params) and callable(getattr(module, kind)), f"needs Params and {kind}"
            modules[path.stem] = module
        except Exception as e:
            del sys.modules[name]
            problems.append(f"{directory.name}/{path.name}: -: {type(e).__name__}: {e}")
    return modules, problems
