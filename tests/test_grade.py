"""Unit tests for scenes/grade.py (pure numpy; no Blender scene). Run: python tests/test_grade.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scenes"))
import numpy as np
import grade

fails = []
def expect(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info)
    if not cond: fails.append(name)

def frame(v, noise=0.0, shape=(90, 160, 3)):
    rng = np.random.default_rng(1)
    return np.clip(v + noise * rng.standard_normal(shape), 0, 1)

white = frame(1.0)
m = grade.metrics(white)
expect("white frame is blown", any(k == "blown" for k, _ in grade.problems(m, "night")), m)
black = frame(0.0)
expect("black frame is black", any(k == "black" for k, _ in grade.problems(grade.metrics(black), "night")))
dim_day = frame(0.12, 0.06)
c = grade.correction(grade.metrics(dim_day), "day")
expect("dark day shot gets brighter", c > 0.5, c)
bright_night = frame(0.6, 0.1)
c = grade.correction(grade.metrics(bright_night), "night")
expect("too-bright night shot gets darker", c < -0.5, c)
ok_night = frame(0.2, 0.08)
expect("good night shot untouched", grade.correction(grade.metrics(ok_night), "night") == 0.0)
expect("night band is darker than day band", grade.band("night")[1] < grade.band("day")[1])
flat = frame(0.4, 0.002)
expect("flat frame flagged", [k for k, _ in grade.problems(grade.metrics(flat), "day")] == ["flat"])
clip = frame(0.4, 0.1); clip[:40, :80] = 1.0       # 22 % clipped highlights in an otherwise fine frame
expect("clipped highlights darken the shot", grade.correction(grade.metrics(clip), "day") < 0, grade.correction(grade.metrics(clip), "day"))
sys.exit(1 if fails else 0)
