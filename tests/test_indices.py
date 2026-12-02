import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from turbidity import indices, boa_offset

def grid(v): return np.full((10, 10), v)

def test_clear_water_negative_ndti():
    r = indices(grid(300), grid(600), grid(100), grid(6))
    assert r["n"] == 100 and r["ndti"] < 0

def test_turbid_water_positive_ndti():
    r = indices(grid(1500), grid(1200), grid(400), grid(6))
    assert r["ndti"] > 0

def test_land_and_cloud_rejected():
    assert indices(grid(1500), grid(1200), grid(2500), grid(5)) is None   # bare soil
    assert indices(grid(300), grid(600), grid(100), grid(9)) is None      # cloud

def test_offset():
    assert boa_offset({"s2:processing_baseline": "05.09"}) == 1000
    assert boa_offset({"s2:processing_baseline": "02.14"}) == 0
    assert boa_offset({"s2:processing_baseline": "05.09", "earthsearch:boa_offset_applied": True}) == 0

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
