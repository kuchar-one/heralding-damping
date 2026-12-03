"""Maximization of the heralding probability over the damping parameters (library of the repository).

The closed forms and solvers are in heralding_damping.core and are re-exported here, so that
`from heralding_damping import maximize` works; the other modules are imported by name, e.g.
`from heralding_damping import lossy_nb`."""
from .core import *  # noqa: F401,F403
from .core import __all__  # noqa: F401
