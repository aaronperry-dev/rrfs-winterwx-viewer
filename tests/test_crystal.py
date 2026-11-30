"""Snow crystal type product: habit classes from temperature and ice supersaturation (Nakaya diagram), the column vote, the catalogue entry, and the page painting classes by nearest cell."""
import re
from pathlib import Path

import numpy as np
import pytest

from rrfs_viewer import diag, winter as W
from rrfs_viewer.catalog import BY_KEY, PRODUCTS

HTML = (Path(__file__).resolve().parent.parent / "site" / "index.html").read_text()
LEVELS = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 600, 500)
COL, NEE, PLA, SEC, DEN = 1, 2, 3, 4, 5


def column(temps, rh=95.0, ps=1010.0, shape=(2, 2)):
    t = np.array(temps, np.float32).reshape(-1, 1, 1) * np.ones((1, *shape), np.float32)
    return t, np.full_like(t, rh), np.full(shape, ps, np.float32)


# ----------------------------------------------------------------------------- physics
def test_vapor_excess_over_ice_is_zero_at_ice_saturation_and_grows_with_rh():
    t = np.float32(-15.0)
    rh_at_ice_sat = 100.0 * 6.112 * np.exp(22.46 * -15.0 / (272.62 - 15.0)) / (6.112 * np.exp(17.62 * -15.0 / (243.12 - 15.0)))
    assert W.vapor_excess_over_ice(t, rh_at_ice_sat) == pytest.approx(0.0, abs=1e-3)
    assert W.vapor_excess_over_ice(t, 100.0) == pytest.approx(0.22, abs=0.03)           # water saturation at -15 C: about 0.2 g/m3 over ice (Nakaya diagram scale)
    assert W.vapor_excess_over_ice(t, 70.0) < 0 < W.vapor_excess_over_ice(t, 95.0)


@pytest.mark.parametrize("t,d,want", [
    (2.0, 0.2, 0), (-2.0, 0.1, PLA), (-5.0, 0.15, NEE), (-5.0, 0.02, COL), (-7.0, 0.1, COL), (-9.0, 0.02, PLA), (-9.0, 0.12, SEC),
    (-11.0, 0.05, SEC), (-15.0, 0.15, DEN), (-15.0, 0.04, SEC), (-15.0, 0.01, PLA), (-20.0, 0.02, PLA), (-20.0, 0.12, SEC), (-30.0, 0.05, COL),
    (-15.0, 0.0, 0), (-15.0, -0.1, 0)])
def test_habit_bands(t, d, want):
    assert int(W.habit_code(np.float32(t), np.float32(d))) == want


def test_saturated_dendritic_growth_zone_gives_dendrites():
    t, rh, ps = column([-11, -12.5, -13, -14, -15, -16, -16.5, -17, -17.5, -25, -38])             # most of the column between -12 and -18 C
    assert (W.crystal_habit(t, rh, LEVELS, ps) == DEN).all()


def test_dry_column_has_no_growth_layer_and_a_barely_supersaturated_one_gives_plain_plates():
    prof = [-15.0] * 11                                                                        # the whole column at the dendrite temperature: only the humidity decides
    for rh, want in ((60.0, 0), (87.0, PLA), (89.0, SEC), (93.0, DEN)):                        # subsaturated, just over ice saturation, a little supersaturated, clearly supersaturated
        t, r, ps = column(prof, rh=rh)
        assert (W.crystal_habit(t, r, LEVELS, ps) == want).all(), rh


def test_thin_saturated_layer_is_not_enough():
    t, rh, ps = column([-8, -9, -10, -11, -12, -14, -16, -18, -20, -28, -38], rh=40.0)
    rh[LEVELS.index(700)] = 99.0                                                                   # one thin moist level between dry ones
    out = W.crystal_habit(t, rh, LEVELS, ps, min_depth_hpa=1000.0)
    assert (out == 0).all()                                                                         # the depth requirement is what rejects it


def test_deepest_most_supersaturated_layer_wins():
    # very moist air from the ground to about 800 hPa at -6..-8 C (columns), dendrite-temperature air above it that is too dry to grow anything
    t, rh, ps = column([-6.2, -6.5, -7.0, -7.2, -7.5, -7.8, -7.9, -12.5, -15.0, -17.0, -20.0], rh=98.0)
    rh[LEVELS.index(750):] = 40.0
    assert (W.crystal_habit(t, rh, LEVELS, ps) == COL).all()
    rh[LEVELS.index(750):] = 98.0                                                                  # now the deep moist dendrite layer above outweighs the shallow columns below
    assert (W.crystal_habit(t, rh, LEVELS, ps) == DEN).all()


def test_missing_profile_is_nan_and_below_ground_levels_use_the_2m_values():
    t, rh, ps = column([-8, -9, -10, -11, -12, -14, -16, -18, -20, -28, -38])
    ps[0, 0] = np.nan
    out = W.crystal_habit(t, rh, LEVELS, ps)
    assert np.isnan(out[0, 0]) and np.isfinite(out[1, 1])
    # high terrain: the surface is at 800 hPa, so every level below it is ground; the 2 m air (-25 C, saturated) must be classified, not the extrapolated -8..-16 C
    t, rh, ps = column([5, 4, 3, 2, 1, -1, -2, -4, -8, -28, -38], ps=800.0)
    cold = W.crystal_habit(t, rh, LEVELS, ps, t_sfc_c=np.full((2, 2), -25.0, np.float32), rh_sfc=np.full((2, 2), 95.0, np.float32))
    assert (cold[0] >= 0).all() and np.isfinite(cold).all()


def test_warm_column_is_no_growth():
    t, rh, ps = column([12, 10, 8, 6, 4, 2, 1, 0.5, 0.2, -1, -3])
    assert (W.crystal_habit(t, rh, LEVELS, ps) == 0).all()


# ----------------------------------------------------------------------------- per-frame diagnostics and catalogue
def test_frame_products_gives_the_crystal_field():
    ny, nx = 20, 24
    prof = [-11, -12.5, -13, -14, -15, -16, -16.5, -17, -17.5, -25, -38]
    Tk = np.stack([np.full((ny, nx), 273.15 + v, np.float32) for v in prof])
    RH = np.full_like(Tk, 95.0)
    ps = np.full((ny, nx), 101000.0, np.float32)
    lon = np.full((ny, nx), -70.6, np.float32)
    lat = np.full((ny, nx), 43.0, np.float32)
    out, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=RH, t2k=np.full((ny, nx), 265.0, np.float32), rh2=np.full((ny, nx), 90.0, np.float32), ps_pa=ps,
                                 terrain_m=np.zeros((ny, nx), np.float32), mslp_pa=None, winds={}, lon=lon, lat=lat)
    assert (out["crystal"] == DEN).all()
    out, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=None, t2k=None, rh2=None, ps_pa=ps, terrain_m=None, mslp_pa=None, winds={}, lon=lon, lat=lat)
    assert "crystal" not in out                                                                     # no humidity, no habit


def test_catalogue_entry():
    p = BY_KEY["crystal"]
    assert p.group == "Snow growth (DGZ)" and p.kind == "inst" and p.nearest and p.dtype == "u8"
    assert len(p.names) == len(p.style.levels) - 1 == 5 and len(p.style.colors) == len(p.style.levels) + 1
    assert list(p.names) == list(W.CRYSTAL_NAMES)
    assert p.thr == (3, 4, 5) and p.thr_dir == "ge"
    assert len({c for c in p.style.colors if c}) == 5                                               # five distinct colours, one per class
    assert [q.key for q in PRODUCTS].count("crystal") == 1
    assert sum(1 for q in PRODUCTS if q.nearest) == 1                                               # only the class map opts out of interpolation


def test_manifest_and_page_support_nearest_painting():
    build = (Path(__file__).resolve().parent.parent / "rrfs_viewer" / "build.py").read_text()
    assert '"nearest": p.nearest' in build
    assert re.search(r"cells = vw\.cells \|\| !!style\.nearest", HTML)
    assert "crystal" not in HTML.split("<script>", 1)[0]                                           # nothing hard-coded in the markup: the product comes from the manifest


# ----------------------------------------------------------------------------- only where it is snowing
def test_crystal_is_blank_unless_precipitation_is_snow():
    n, ny, nx = 2, 1, 5
    cry = np.full((n, ny, nx), 5.0, np.float32)
    cry[:, :, 4] = 0.0                                                         # a snowing cell without a growth layer stays 0, not blank
    psnow = np.array([[[100, 95, 89, 0, 100]], [[0, 100, 50, 100, 100]]], np.float32)     # percent snow where precipitation falls, 0 where none
    res = diag.series_products({"crystal": cry, "psnow": psnow}, [3, 6])["crystal"]
    assert np.isnan(res[0, 0, 2]) and np.isnan(res[0, 0, 3])                   # 89 % snow, and no precipitation
    assert list(res[0, 0, [0, 1, 4]]) == [5.0, 5.0, 0.0]
    assert np.isnan(res[1, 0, 0]) and np.isnan(res[1, 0, 2]) and res[1, 0, 1] == 5.0
    bs = np.array([[[100, np.nan, 40, 95, 100]]] * n, np.float32)              # no model type: the profile type decides, NaN where nothing falls
    res = diag.series_products({"crystal": cry, "bsnow": bs}, [3, 6])["crystal"]
    assert res[0, 0, 0] == 5.0 and np.isnan(res[0, 0, 1]) and np.isnan(res[0, 0, 2]) and res[0, 0, 3] == 5.0
    assert np.isnan(diag.series_products({"crystal": cry}, [3, 6])["crystal"]).all()      # no type information at all: nothing is claimed
    assert "crystal" not in diag.series_products({"snow_mean": np.zeros((n, ny, nx), np.float32)}, [3, 6])


# ----------------------------------------------------------------------------- legend icons
def test_icons_are_defined_for_every_class_and_drawn_by_the_page():
    import json, shutil, subprocess, textwrap
    p = BY_KEY["crystal"]
    assert len(p.icons) == len(p.names) == 5 and len(set(p.icons)) == 5
    assert '"icons": list(p.icons)' in (Path(__file__).resolve().parent.parent / "rrfs_viewer" / "build.py").read_text()
    assert "style.icons[i]" in HTML                                                                 # drawn inside the colour block of each class by drawLegend
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    i = HTML.index("function crystalPath")
    src = HTML[i:HTML.index("\n}\n", i) + 3]
    js = textwrap.dedent("""
        const kinds = %s; const out = {};
        for (const k of kinds) { let n = 0, bad = 0;
          const num = v => { if (!Number.isFinite(v)) bad++; };
          const ctx = { beginPath() { n = 0; }, closePath() {}, moveTo(x, y) { n++; num(x); num(y); }, lineTo(x, y) { n++; num(x); num(y); } };
          crystalPath(ctx, k, 10); out[k] = [n, bad]; }
        console.log(JSON.stringify(out));
    """) % json.dumps(list(p.icons))
    res = subprocess.run([node, "-e", src + js], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    got = json.loads(res.stdout)
    assert all(n >= 6 and bad == 0 for n, bad in got.values()), got                                 # every icon traces real, finite geometry
