"""700 hPa banding products added after the frontogenesis map: warm advection, 700 hPa temperature (with the -12 / -18 degC lines), 700 hPa wind speed,
and the page's always-drawn 700 hPa band lines (frontogenesis contours and the -12 degC line over every RRFS map, no switch)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rrfs_viewer import diag, pipeline, winter as W
from rrfs_viewer.catalog import BY_KEY, GROUPS, PRODUCTS, STORE
from rrfs_viewer import encode

HTML = (Path(__file__).resolve().parent.parent / "site" / "index.html").read_text()
LEVELS = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 600, 500)


# ----------------------------------------------------------------------------- physics
def test_temperature_advection_sign_and_magnitude():
    ny, nx, dx = 100, 120, 3000.0
    x = np.arange(nx)[None, :] * dx * np.ones((ny, 1))
    y = np.arange(ny)[:, None] * dx * np.ones((1, nx))
    g = 5.0 / 1e5                                               # 5 K per 100 km
    t = 270.0 - g * (x - x.mean())                              # colder to the east
    u10 = np.full_like(x, 10.0)
    warm = W.temp_advection_k_per_hr(t, u10, np.zeros_like(x), dx)       # blowing toward the east, i.e. from the warm west: warm advection
    assert warm[50, 60] == pytest.approx(10.0 * g * 3600.0, rel=0.02)       # 1.8 K/h
    cold = W.temp_advection_k_per_hr(t, -u10, np.zeros_like(x), dx)
    assert cold[50, 60] == pytest.approx(-10.0 * g * 3600.0, rel=0.02)
    along = W.temp_advection_k_per_hr(t, np.zeros_like(x), u10, dx)        # wind along the isotherms: no advection
    assert abs(along[50, 60]) < 1e-3
    ty = 270.0 - g * (y - y.mean())                                        # colder to the north: a south wind (v > 0, blowing toward the north) is warm advection
    assert W.temp_advection_k_per_hr(ty, np.zeros_like(x), u10, dx)[50, 60] == pytest.approx(10.0 * g * 3600.0, rel=0.02)
    assert W.temp_advection_k_per_hr(ty, np.zeros_like(x), -u10, dx)[50, 60] == pytest.approx(-10.0 * g * 3600.0, rel=0.02)
    assert np.allclose(W.temp_advection_k_per_hr(np.full_like(x, 270.0), u10, u10, dx), 0.0)
    ok = W.temp_advection_k_per_hr(np.where(x < 3 * dx, np.nan, t), u10, np.zeros_like(x), dx)           # missing data is carried, not spread
    assert np.isnan(ok[50, 0]) and np.isfinite(ok[50, 60])


# ----------------------------------------------------------------------------- catalogue and storage
def test_new_products_are_member_products_in_the_right_groups():
    for key, group in (("t700", "Low-level cold air"), ("w700", "Low-level cold air"), ("wadv700", "Forcing & banding")):
        p = BY_KEY[key]
        assert p.group == group and p.kind == "inst" and not p.refs and not p.single and not p.pmm and not p.sam
        assert key in pipeline.MEMBER_KEYS
        assert p.group in GROUPS
    assert [p.key for p in PRODUCTS if p.group == "Forcing & banding"][:2] == ["fronto700", "wadv700"]
    assert [p.key for p in PRODUCTS if p.group == "Low-level cold air"].index("t700") > [p.key for p in PRODUCTS if p.group == "Low-level cold air"].index("t850")


def test_new_products_cover_their_physical_range():
    for key, lo_ok, hi_ok in (("t700", -35.0, 15.0), ("w700", 0.0, 150.0), ("wadv700", -8.0, 8.0)):
        p = BY_KEY[key]
        hi = p.lo + p.step * (encode.top_code(p) - 1)
        assert p.lo <= lo_ok and hi >= hi_ok, (key, p.lo, hi)
        assert list(p.thr) == sorted(p.thr, reverse=(p.thr_dir == "le")), key
    assert [v for v, _ in BY_KEY["t700"].lines] == [-12.0, -18.0]              # the growth-zone edges, as dashed lines on the 700 hPa temperature map


def test_frame_products_gives_the_three_new_fields():
    ny, nx = 60, 70
    dx = 3000.0
    x = np.arange(nx)[None, :] * dx * np.ones((ny, 1))
    base = 262.0 - 4.0e-5 * (x - x.mean())                                  # 700 hPa: colder to the east
    Tk = np.stack([np.full((ny, nx), 280.0 - 0.05 * (1000 - p), np.float32) for p in LEVELS])
    Tk[LEVELS.index(700)] = base
    lon = np.full((ny, nx), -70.6, np.float32)                              # no Lambert rotation at the projection's central meridian
    lat = np.full((ny, nx), 43.0, np.float32)
    u = np.full((ny, nx), 15.0, np.float32)
    z = np.zeros((ny, nx), np.float32)
    winds = {700: (u, z), 850: (u, z), 925: (u, z), 500: (u, z)}
    out, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=None, t2k=None, rh2=None, ps_pa=None, terrain_m=None, mslp_pa=None, winds=winds, lon=lon, lat=lat)
    for k in ("t700", "w700", "wadv700", "fronto700"):
        assert k in out and np.isfinite(out[k]).all(), k
    assert out["t700"][30, 35] == pytest.approx(base[30, 35] - 273.15, abs=0.01)
    assert out["w700"][30, 35] == pytest.approx(15.0 * W.MPH_PER_MS, rel=1e-4)
    assert out["wadv700"][30, 35] == pytest.approx(15.0 * 4.0e-5 * 3600.0, rel=0.03)      # warm advection: wind from the warm west
    ps = np.full((ny, nx), 100000.0, np.float32)                          # 700 hPa is above the ground here
    ps[:, :10] = 65000.0                                                   # ... and below it (terrain above 700 hPa) in the west: the maps are left blank there
    out2, _ = diag.frame_products(t_levels=LEVELS, Tk=Tk, RH=None, t2k=None, rh2=None, ps_pa=ps, terrain_m=None, mslp_pa=None, winds=winds, lon=lon, lat=lat)
    assert np.isnan(out2["t700"][:, :10]).all() and np.isfinite(out2["t700"][:, 20:]).all()
    assert np.isnan(out2["w700"][:, :10]).all() and np.isfinite(out2["w700"][:, 20:]).all()


# ----------------------------------------------------------------------------- the page: switch, loader and drawing (JS run in node)
def _function_source(name: str, asynchronous: bool = False) -> str:
    i = HTML.index(f"function {name}(")
    depth, j = 0, HTML.index("{", i)
    for k in range(j, len(HTML)):
        depth += HTML[k] == "{"
        depth -= HTML[k] == "}"
        if depth == 0:
            return ("async " if asynchronous else "") + HTML[i:k + 1]
    raise AssertionError


def test_band_lines_are_hard_coded_not_a_switch():
    assert "700 hPa band lines" not in re.search(r"const GIS_KEYS = .*", HTML).group(0)      # no Map Layers switch for them
    assert not re.search(r"const GIS_DEFAULT = \{[^}]*\bb:", HTML) and "gisOn.b" not in HTML
    assert "drawBand(ctx, v, MAP, vw)" in HTML and "bandFor(p, mode, state.frame, v)" in HTML          # drawn on the main map and the small maps, every time
    assert "bandFor(p, m, state.frame, v)" in HTML
    assert 'const BD_KEYS = ["fronto700", "t700"]' in HTML and "const bdKeep = BD_KEYS" in HTML      # the two products stay loaded while other products are shown
    assert '["z", "0 °C / 0 °F lines"]' in HTML                                                       # the original switch is untouched


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_band_lines_draw_and_load_in_node():
    consts = "\n".join(re.search(rf"^const {n} = .*$", HTML, re.M).group(0) for n in ("BD_KEYS", "BD_FG", "BD_GREEN"))
    js = f"""
    const nx = 40, ny = 30;
    const D = {{ grid: {{ nx, ny }}, products: [{{ key: "fronto700" }}, {{ key: "t700" }}] }};
    const viewOrigin = () => ({{ u0: 0, v0: 0 }}), sigCache = new WeakMap();
    class Path2D {{ moveTo() {{}} lineTo() {{}} }}
    const calls = [];
    const ctx = new Proxy({{}}, {{ get: (t, k) => k in t ? t[k] : (...a) => {{ calls.push([k, a, t.strokeStyle, t.lineWidth]); }}, set: (t, k, v) => (t[k] = v, true) }});
    {consts}
    {_function_source("isoPolylines")}
    {_function_source("drawBand")}
    {_function_source("bandFor", True)}
    let fzT2 = async (t2) => t2.key === "fronto700" ? new Float32Array(nx * ny).map((_, i) => (i % nx) * 0.7) : new Float32Array(nx * ny).map((_, i) => -4 - Math.floor(i / nx) * 0.6);
    const fzSmooth = a => a;
    (async () => {{
      const g = {{ x: 0, y: 0, w: 400, h: 300 }}, p = {{ key: "snow_kuchera" }};
      const bd = await bandFor(p, "mean", 0, {{ values: new Float32Array(4) }});
      const own1 = await bandFor({{ key: "fronto700" }}, "mean", 0, {{ values: new Float32Array(4) }});      // a map does not repeat its own lines
      const own2 = await bandFor({{ key: "t700" }}, "mean", 0, {{ values: new Float32Array(4) }});
      const none = await bandFor(p, "mean", 0, null);                       // no field: nothing
      const hrrr = await bandFor({{ key: "hr_x", single: "HRRR" }}, "mean", 0, {{ values: new Float32Array(4) }});
      const cat = await bandFor({{ key: "refl_ptype", cat: true }}, "mean", 0, {{ values: new Float32Array(4) }});
      fzT2 = async () => {{ throw new Error("boom"); }};
      const failed = await bandFor(p, "mean", 0, {{ values: new Float32Array(4) }});
      drawBand(ctx, {{ bd }}, g, {{ z: 1 }}, 1);
      const strokes = calls.filter(c => c[0] === "stroke"), colors = new Set(strokes.map(c => c[2]));
      const widths = new Set(strokes.filter(c => c[2] === "#111").map(c => c[3]));
      drawBand(ctx, {{ bd: null }}, g, {{ z: 1 }}, 1);                  // nothing to draw: no error
      console.log(JSON.stringify({{ ok: !!bd && !!bd.fg && !!bd.t7, own: [own1.fg === null && !!own1.t7, own2.t7 === null && !!own2.fg], none, hrrr, cat, failed, present: bd.present, colors: [...colors], widths: [...widths].sort((a, b) => a - b) }}));
    }})();
    """
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["ok"] and out["own"] == [True, True]
    assert out["none"] is None and out["hrrr"] is None and out["cat"] is None and out["failed"] is None      # no field, HRRR, categorical and failed loads draw nothing
    assert out["present"] == [True, True]                                  # frontogenesis (5, 10 and 20 all crossed) and the -12 degC line were found
    assert "#0b6b3a" in out["colors"] and "#111" in out["colors"]
    assert out["widths"] == [1.5, 2.4, 3.4]                               # thicker contours for stronger forcing
