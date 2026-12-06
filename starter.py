"""Assignment 2 helpers. No planner, timing or filtering solution is included."""
from pathlib import Path
import json
import math

DATA = Path(__file__).resolve().parent / 'data'

def load(name):
    with (DATA / (name + '.json')).open() as handle:
        return json.load(handle)

def wrap(angle):
    """Wrap a scalar heading or residual to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi
