"""Dominant snow crystal type: twelve classes from temperature, ice supersaturation, supercooled liquid and convective depth in the column; snow-only mask;
the catalogue entry (ColorBrewer Paired, nominal classes); the page's most-common-class vote, per-class probability and legend icons."""
import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from rrfs_viewer import diag, winter as W
from rrfs_viewer.catalog import BY_KEY, PRODUCTS

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "site" / "index.html").read_text()
LEVELS = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 600, 500)
(NEEDLES, COLUMNS, ROSETTES, CAPPED, PLATES, SECTORED, STELLAR_PLATES, DENDRITES, FERNLIKE, IRREGULAR, RIMED, GRAUPEL) = range(1, 13)
DEEP_DGZ = [-11, -12.5, -13, -14, -15, -16, -16.5, -17, -17.5, -25, -38]          # most of the column between -12 and -18 C


def column(temps, rh=95.0, ps=1010.0, shape=(2, 2)):
    t = np.array(temps, np.float32).reshape(-1, 1, 1) * np.ones((1, *shape), np.float32)
    r = np.full_like(t, rh) if np.isscalar(rh) else np.array(rh, np.float32).reshape(-1, 1, 1) * np.ones((1, *shape), np.float32)
    return t, r, np.full(shape, ps, np.float32)


def habit(temps, rh, **kw):
    t, r, ps = column(temps, rh)
    out = W.crystal_habit(t, r, LEVELS, ps, **kw)
    assert (out == out[0, 0]).all()
    return int(out[0, 0])


# ----------------------------------------------------------------------------- physics
def test_vapor_excess_over_ice_is_zero_at_ice_saturation_and_grows_with_rh():
    t = np.float32(-15.0)
    rh_at_ice_sat = 100.0 * 6.112 * np.exp(22.46 * -15.0 / (272.62 - 15.0)) / (6.112 * np.exp(17.62 * -15.0 / (243.12 - 15.0)))
    assert W.vapor_excess_over_ice(t, rh_at_ice_sat) == pytest.approx(0.0, abs=1e-3)
    assert W.vapor_excess_over_ice(t, 100.0) == pytest.approx(0.22, abs=0.03)           # water saturation at -15 C: about 0.2 g/m3 over ice (Nakaya diagram scale)
    assert W.vapor_excess_over_ice(t, 70.0) < 0 < W.vapor_excess_over_ice(t, 95.0)


@pytest.mark.parametrize("t,d,want", [
    (2.0, 0.2, 0), (-2.0, 0.02, PLATES), (-2.0, 0.15, STELLAR_PLATES), (-5.0, 0.15, NEEDLES), (-5.0, 0.02, COLUMNS), (-7.0, 0.1, COLUMNS),
    (-9.0, 0.02, PLATES), (-9.0, 0.12, SECTORED), (-11.0, 0.005, PLATES), (-11.0, 0.05, SECTORED), (-11.0, 0.15, STELLAR_PLATES),
    (-15.0, 0.01, PLATES), (-15.0, 0.04, STELLAR_PLATES), (-15.0, 0.1, DENDRITES), (-15.0, 0.2, FERNLIKE),
    (-20.0, 0.02, PLATES), (-20.0, 0.12, SECTORED), (-30.0, 0.05, ROSETTES), (-30.0, 0.005, IRREGULAR), (-15.0, 0.0, 0), (-15.0, -0.1, 0)])
def test_habit_bands(t, d, want):
    assert int(W.habit_code(np.float32(t), np.float32(d))) == want


def test_moist_adiabat_is_about_6_to_7_k_per_km_in_cold_saturated_air():
    assert 5.5 < float(W.moist_adiabatic_lapse_k_km(-5.0, 850.0)) < 7.5
    assert float(W.moist_adiabatic_lapse_k_km(-5.0, 850.0)) < float(W.moist_adiabatic_lapse_k_km(-30.0, 600.0))      # the drier, colder air is closer to the dry adiabat


# ----------------------------------------------------------------------------- the column
def test_saturated_dendritic_growth_zone_gives_dendrites_and_near_water_saturation_fernlike():
    assert habit(DEEP_DGZ, 93.0) == DENDRITES
    assert habit(DEEP_DGZ, 99.0) == FERNLIKE


def test_humidity_ladder_at_the_dendrite_temperature():
    # the whole column at -15 C: only the humidity decides (liquid saturation, which would rime, is kept out by the RH below 98)
    for rh, want in ((60.0, 0), (87.0, PLATES), (88.0, STELLAR_PLATES), (91.0, DENDRITES), (97.0, FERNLIKE)):
        assert habit([-15.0] * 11, rh) == want, rh


def test_cold_column_gives_bullet_rosettes_and_a_dry_one_irregulars():
    cold = [-30.0] * 11
    assert habit(cold, 90.0) == ROSETTES
    assert habit(cold, 76.0) == IRREGULAR                                                    # just over ice saturation (about 75 % RH w.r.t. water at -30 C): no shape to speak of
    assert habit(cold, 60.0) == 0


def test_needles_in_the_minus_4_to_minus_6_band():
    assert habit([-4.2, -4.5, -4.8, -5, -5.2, -5.4, -5.6, -5.8, -5.9, -30, -40], [99.0] * 9 + [30.0, 30.0]) == NEEDLES                    # near water saturation (and not called rimed)


def test_capped_columns_where_column_and_plate_growth_share_the_column():
    t = [-6.3, -6.6, -6.9, -7.2, -7.5, -7.8, -9.0, -9.5, -9.9, -30, -40]                       # columns below, plates above
    rh = [96.0] * 9 + [30.0, 30.0]                                                             # dry above
    assert habit(t, rh) == CAPPED
    assert habit([-6.3, -6.6, -6.9, -7.2, -7.5, -7.8, -7.85, -7.9, -7.95, -30, -40], rh) == COLUMNS   # columns only


def test_deepest_most_supersaturated_layer_wins():
    t = [-6.2, -6.5, -7.0, -7.2, -7.5, -7.8, -7.9, -12.5, -15.0, -17.0, -20.0]
    rh = np.array([93.0] * 11, np.float32)
    rh[LEVELS.index(750):] = 40.0                                                                # dry above: columns only
    assert habit(t, rh) == COLUMNS
    rh[LEVELS.index(750):] = 93.0                                                                # a deep dendrite layer now outweighs the shallow columns
    assert habit(t, rh) == DENDRITES


def test_rimed_where_supercooled_liquid_saturated_air_is_deep_and_stable():
    t = [-1, -1.5, -2, -2.5, -3, -3.5, -3.8, -3.9, -4.5, -25, -38]
    rh = [99.5] * 9 + [50.0] * 2
    assert habit(t, rh) == RIMED
    assert habit(t, [96.0] * 9 + [50.0] * 2) != RIMED                                           # below the liquid-saturation threshold: no rime
    assert habit(t, [99.5, 99.5] + [50.0] * 9) != RIMED                                         # only a thin liquid layer
    assert habit([-4.2, -4.5, -4.8, -5, -5.2, -5.4, -5.6, -5.8, -5.9, -30, -40], [99.5] * 9 + [30.0, 30.0]) == NEEDLES    # a needle column is not called rimed


def test_graupel_where_the_liquid_layer_is_convective():
    t = [-1, -3, -5, -7, -9, -12, -16, -20, -24, -34, -48]                                      # steep: 8 K or more per 25 hPa near the ground
    assert habit(t, 99.5) == GRAUPEL
    stable = [-5, -5.2, -5.4, -5.6, -5.8, -6.2, -6.6, -7.0, -7.4, -25, -40]                      # same depth of liquid-saturated air but nearly isothermal
    assert habit(stable, [99.5] * 9 + [50.0, 50.0]) == RIMED


def test_missing_profile_is_nan_and_below_ground_levels_use_the_2m_values():
    t, rh, ps = column(DEEP_DGZ)
    ps[0, 0] = np.nan
    out = W.crystal_habit(t, rh, LEVELS, ps)
    assert np.isnan(out[0, 0]) and np.isfinite(out[1, 1])
    t, rh, ps = column([5, 4, 3, 2, 1, -1, -2, -4, -8, -28, -38], ps=800.0)                      # high terrain: levels under the ground must not be classified
    cold = W.crystal_habit(t, rh, LEVELS, ps, t_sfc_c=np.full((2, 2), -25.0, np.float32), rh_sfc=np.full((2, 2), 90.0, np.float32))
    assert np.isfinite(cold).all() and (cold >= 0).all() and (cold <= 12).all()


def test_warm_column_is_no_growth():
    assert habit([12, 10, 8, 6, 4, 2, 1, 0.5, 0.2, -1, -3], 95.0) == 0


# ----------------------------------------------------------------------------- per-frame diagnostics
def test_frame_products_gives_the_crystal_field():
    ny, nx = 20, 24
    Tk = np.stack([np.full((ny, nx), 273.15 + v, np.float32) for v in DEEP_DGZ])
    RH = np.full_like(Tk, 93.0)
    ps = np.full((ny, nx), 101000.0, np.float32)
    lon = np.full((ny, nx), -70.6, np.float32)
    lat = np.full((ny, nx), 43.0, np.float32)
    out, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=RH, t2k=np.full((ny, nx), 265.0, np.float32), rh2=np.full((ny, nx), 90.0, np.float32), ps_pa=ps,
                                 terrain_m=np.zeros((ny, nx), np.float32), mslp_pa=None, winds={}, lon=lon, lat=lat)
    assert (out["crystal"] == DENDRITES).all()
    out, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=None, t2k=None, rh2=None, ps_pa=ps, terrain_m=None, mslp_pa=None, winds={}, lon=lon, lat=lat)
    assert "crystal" not in out                                                                     # no humidity, no type


def test_crystal_is_blank_unless_precipitation_is_snow():
    n, ny, nx = 2, 1, 5
    cry = np.full((n, ny, nx), 8.0, np.float32)
    cry[:, :, 4] = 0.0                                                         # a snowing cell without a growth layer stays 0, not blank
    psnow = np.array([[[100, 95, 89, 0, 100]], [[0, 100, 50, 100, 100]]], np.float32)     # percent snow where precipitation falls, 0 where none
    res = diag.series_products({"crystal": cry, "psnow": psnow}, [3, 6])["crystal"]
    assert np.isnan(res[0, 0, 2]) and np.isnan(res[0, 0, 3])                   # 89 % snow, and no precipitation
    assert list(res[0, 0, [0, 1, 4]]) == [8.0, 8.0, 0.0]
    assert np.isnan(res[1, 0, 0]) and np.isnan(res[1, 0, 2]) and res[1, 0, 1] == 8.0
    bs = np.array([[[100, np.nan, 40, 95, 100]]] * n, np.float32)              # no model type: the profile type decides, NaN where nothing falls
    res = diag.series_products({"crystal": cry, "bsnow": bs}, [3, 6])["crystal"]
    assert res[0, 0, 0] == 8.0 and np.isnan(res[0, 0, 1]) and np.isnan(res[0, 0, 2]) and res[0, 0, 3] == 8.0
    assert np.isnan(diag.series_products({"crystal": cry}, [3, 6])["crystal"]).all()      # no type information at all: nothing is claimed
    assert "crystal" not in diag.series_products({"snow_mean": np.zeros((n, ny, nx), np.float32)}, [3, 6])


# ----------------------------------------------------------------------------- catalogue
PAIRED = ["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c", "#fdbf6f", "#ff7f00", "#cab2d6", "#6a3d9a", "#ffff99", "#b15928"]


def test_catalogue_entry():
    p = BY_KEY["crystal"]
    assert p.title == "Dominant Snow Crystal Type" and p.label == "Dominant snow crystal type"
    assert p.group == "Snow growth (DGZ)" and p.kind == "inst" and p.nearest and p.nominal and p.dtype == "u8"
    assert list(p.names) == list(W.CRYSTAL_NAMES) and len(p.names) == 12
    assert list(p.style.colors[1:13]) == PAIRED                                             # ColorBrewer 12-class Paired, in its own order
    assert len(p.style.levels) == 13 and len(p.style.colors) == 14
    assert p.thr == tuple(range(1, 13)) and p.thr_dir == "eq" and p.thr_default == 8        # probability of a chosen class; opens on stellar dendrites
    assert len(p.icons) == 12 and len(set(p.icons)) == 12
    assert [q.key for q in PRODUCTS].count("crystal") == 1
    assert sum(1 for q in PRODUCTS if q.nearest) == 1 and sum(1 for q in PRODUCTS if q.nominal) == 1


def test_paired_palette_is_distinguishable_with_the_class_names_as_a_second_cue():
    assert len(set(PAIRED)) == 12                                                           # twelve distinct colours; the legend also names and draws every class


def test_manifest_exports_the_class_fields():
    build = (ROOT / "rrfs_viewer" / "build.py").read_text()
    for key in ('"nearest": p.nearest', '"icons": list(p.icons)', '"nominal": p.nominal', '"thr_default": p.thr_default'):
        assert key in build


# ----------------------------------------------------------------------------- the page
def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i:HTML.index("\n}\n", i) + 3]


def _node(js):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    res = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_page_paints_classes_by_nearest_cell_and_offers_only_vote_and_probability():
    assert re.search(r"cells = vw\.cells \|\| !!style\.nearest", HTML)
    assert 'p.nominal ? MODES.filter(x => x[0] === "mode" || x[0] === "prob")' in HTML
    assert 'state.mode = "mode"' in HTML                                                       # a leftover mean / percentile mode falls back to the vote
    assert "!(l === \"pctl\" && (p.cat || p.nominal))" in HTML                                  # no percentile panels of unordered classes
    assert 'dir === "eq" ? Math.round(v) === thr' in HTML


def test_most_common_class_vote_and_class_probability():
    js = textwrap.dedent(f"""
        const PCT_MODES = {{ p50: 0.5 }};
        {_fn("modeClass")}
        {_fn("reduce")}
        const a = [Float32Array.from([8, 8, NaN, 0, 3]), Float32Array.from([8, 5, NaN, 0, 4]), Float32Array.from([2, 5, NaN, 7, 4]), Float32Array.from([2, 5, 1, 7, NaN])];
        console.log(JSON.stringify({{ vote: Array.from(modeClass(a)), reduce: Array.from(reduce(a, "mode")),
          p8: Array.from(reduce(a, "prob", 8, "eq")), p5: Array.from(reduce(a, "prob", 5, "eq")) }}));
    """)
    got = _node(js)
    assert got["vote"] == got["reduce"]
    assert got["vote"][0] == 2 and got["vote"][1] == 5 and np.isnan(np.nan) and got["vote"][2] == 1     # a tie (8 and 2: two members each) goes to the lower class
    assert got["vote"][3] == 0 and got["vote"][4] == 4                                           # class 0 (no growth layer) can win; NaN members do not vote
    assert got["p8"][0] == 50 and got["p5"][1] == 75 and got["p8"][4] == 0                       # a share of the members with exactly that class


def test_legend_icons_are_drawn_for_every_class():
    p = BY_KEY["crystal"]
    js = textwrap.dedent(f"""
        {_fn("crystalPath")}
        const out = {{}};
        for (const k of {json.dumps(list(p.icons))}) {{ let n = 0, bad = 0;
          const num = v => {{ if (!Number.isFinite(v)) bad++; }};
          const ctx = {{ beginPath() {{ n = 0; }}, closePath() {{}}, moveTo(x, y) {{ n++; num(x); num(y); }}, lineTo(x, y) {{ n++; num(x); num(y); }}, arc(x, y, r) {{ n++; num(x); num(y); num(r); }} }};
          crystalPath(ctx, k, 10); out[k] = [n, bad]; }}
        console.log(JSON.stringify(out));
    """)
    got = _node(js)
    assert set(got) == set(p.icons)
    assert all(n >= 6 and bad == 0 for n, bad in got.values()), got                             # every icon traces real, finite geometry
    assert "style.icons[i]" in HTML and "style.names.length === n" in HTML
