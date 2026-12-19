"""A missing pure-pip dependency is installed once instead of failing the run (the machine heals itself). A still-missing one hard-fails."""
import importlib, subprocess, sys


def need(mod, pip=None):
    try:
        return importlib.import_module(mod)
    except ImportError:
        for extra in ([], ["--break-system-packages"]):
            if subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip or mod, *extra]).returncode == 0:
                break
        importlib.invalidate_caches()
        return importlib.import_module(mod)
