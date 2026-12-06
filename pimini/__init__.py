"""PiMini v0.1 ultra-lean 24x7 local personal assistant harness."""

__version__ = "0.1.0"

# Avoid eager heavy imports so `python -m pimini daemon` keeps <25 MB idle RSS.
def __getattr__(name: str):
    if name in {"TaskResult", "run_task"}:
        from pimini import api

        return getattr(api, name)
    raise AttributeError(f"module 'pimini' has no attribute {name!r}")


__all__ = ["TaskResult", "__version__", "run_task"]
