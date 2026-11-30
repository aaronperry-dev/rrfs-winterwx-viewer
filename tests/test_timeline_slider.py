"""The forecast-time slider under the hour buttons: present, sized to the number of frames, kept in step with the selected frame, and not double-stepped by the arrow keys."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "site" / "index.html").read_text()


def test_slider_markup_and_wiring():
    assert re.search(r'<input type="range" id="tl-range" min="0" max="0" step="1"', HTML)
    assert 'rg.max = String(Math.max(0, n - 1))' in HTML                                      # one step per forecast frame
    assert 'rg.addEventListener("input", () => set({ frame: +rg.value }))' in HTML              # dragging selects the frame
    assert 'rg.value = String(f)' in HTML                                                     # stepping, playing and the hour buttons move the thumb
    assert 'aria-valuetext' in HTML
    assert re.search(r'e\.target\.tagName === "INPUT"', HTML)                                  # the page's arrow-key stepping leaves a focused slider to the browser (no double step)


def test_slider_thumb_is_centred_on_the_hour_cells():
    css = re.search(r"#tl-range \{[^}]*\}", HTML).group(0)
    assert "calc(50% / var(--n) - var(--thumb) / 2)" in css                                   # first thumb position = middle of the first cell
    assert "calc(100% * (var(--n) - 1) / var(--n) + var(--thumb))" in css                     # last thumb position = middle of the last cell
