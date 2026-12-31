"""The local web server of DiffLens: a REST API, an event stream for a run, and the page."""

from difflens.api.app import create_app
from difflens.api.live_engine import unload_active_engine

__all__ = ["create_app", "unload_active_engine"]
