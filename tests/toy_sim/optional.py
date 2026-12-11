"""A Task with a training-only dependency, imported in a `try` that catches ImportError: the browser runs
without it, so the bundle check skips it."""

from ei_rl import sim

try:
    import torch  # noqa: F401
    from ei_rl.sim import native  # noqa: F401
except ImportError:
    torch = native = None


class Optional(sim.Task):
    pass
