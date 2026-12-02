import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from disturbance import top_patches, classify, first_disturbance, filter_patches, year_colour, VEG, BARE, WATER, TURBID, MIXED

def test_classify():
    ndvi = np.array([0.8, 0.1, 0.4, -0.2, -0.2, 0.9], dtype="float32")
    nv = np.array([5, 5, 5, 4, 4, 0]); nw = np.array([0, 0, 0, 4, 4, 0]); nt = np.array([0, 0, 0, 0, 3, 0])
    assert classify(ndvi, nv, nw, nt).tolist() == [VEG, BARE, MIXED, WATER, TURBID, 0]

def test_first_disturbance_needs_persistence():
    #            stays veg  mined 2021  one-year blip  not veg at start  cleared in last year
    stack = np.array([[[VEG, VEG, VEG, BARE, VEG]],
                      [[VEG, VEG, BARE, BARE, VEG]],
                      [[VEG, BARE, VEG, BARE, VEG]],
                      [[VEG, TURBID, VEG, BARE, BARE]]], dtype="uint8")
    assert first_disturbance(stack, [2019, 2020, 2021, 2022]).tolist() == [[0, 2021, 0, 0, 2022]]

def test_filter_patches():
    first = np.zeros((20, 20), dtype="uint16"); pond = np.zeros((20, 20), dtype=bool)
    first[1:5, 1:5] = 2021; pond[2, 2] = True        # 16 px with pond -> likely mining
    first[10:14, 10:14] = 2022                        # 16 px, no pond -> other clearing
    first[18, 18] = 2022                              # single pixel -> dropped
    f, likely = filter_patches(first, pond)
    assert f[18, 18] == 0 and (f > 0).sum() == 32
    assert likely[1:5, 1:5].all() and not likely[10:14, 10:14].any()

def test_top_patches():
    first = np.zeros((30, 30), dtype="uint16"); likely = np.zeros((30, 30), dtype=bool)
    first[2:6, 2:6] = 2021; likely[2:6, 2:6] = True                 # 16 px
    first[10:20, 10:20] = 2022; first[10:12, 10:20] = 2020; likely[10:20, 10:20] = True   # 100 px
    top = top_patches(first, likely, n=5)
    assert [p["pixels"] for p in top] == [100, 16]
    assert top[0]["year_from"] == 2020 and top[0]["year_main"] == 2022 and top[0]["rows"] == (10, 20)
    assert top_patches(first, np.zeros((30, 30), dtype=bool)) == []

def test_colours():
    assert year_colour(0, 7) == (255, 221, 51) and year_colour(6, 7) == (214, 36, 159) and year_colour(0, 1)

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
