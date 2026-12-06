"""Provided headless configuration/edge checks for the tabletop arm."""
from pathlib import Path
import numpy as np
import mujoco

START = (-1.1, 0.0)
GOAL = (1.1, 0.0)
EDGE_RESOLUTION = 0.002  # Maximum joint-space interpolation increment (radians).


class ArmScene:
    def __init__(self, scene="A"):
        if scene not in ("A", "B"):
            raise ValueError("Use scene A or B")
        xml = Path(__file__).resolve().parent / "data" / ("tabletop_arm.xml" if scene == "A" else "tabletop_arm_b.xml")
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.bounds = tuple(tuple(map(float, row)) for row in self.model.jnt_range)
        self.boxes = {self.model.geom("box").id}
        if scene == "B":
            self.boxes.add(self.model.geom("box_b").id)
        self.links = {self.model.geom("upper_link").id, self.model.geom("lower_link").id}
        self.tip = self.model.site("tip").id
        self.edge_checks = 0

    def _pose(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (2,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected two finite angles in radians")
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def config_free(self, q):
        if len(q) != 2 or not all(lo <= x <= hi for x, (lo, hi) in zip(q, self.bounds)):
            return False
        self._pose(q)
        for c in self.data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.boxes and b in self.links) or (b in self.boxes and a in self.links):
                return False
        return True

    def edge_free(self, q0, q1):
        self.edge_checks += 1
        a, b = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
        if a.shape != (2,) or b.shape != (2,) or not np.all(np.isfinite([a, b])):
            return False
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / EDGE_RESOLUTION)))
        return all(self.config_free(q) for q in np.linspace(a, b, n + 1))

    def arm_points(self, q):
        """Shoulder, elbow and tip as a (3,2) array, for plotting workspace poses."""
        self._pose(q)
        return np.vstack((self.data.body("upper").xpos[:2],
                          self.data.body("lower").xpos[:2],
                          self.data.site_xpos[self.tip, :2]))
