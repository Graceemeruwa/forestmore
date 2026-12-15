"""Cartographic furniture for maps: a border with latitude/longitude labels, a scale bar and a north arrow.

`add_frame(m)` adds them to an interactive folium (Leaflet) map; the labels follow panning and zooming.
`frame_axes(ax, grid)` adds them to a matplotlib map drawn in UTM metres (PDF bulletin).
Coordinates are WGS 84, in degrees and decimal minutes (e.g. 7°26.40'N, 3°53.70'E).
"""

from __future__ import annotations

import math

# tick spacings in degrees: 0.1', 0.2', 0.5', 1', 2', 5', 10', 30', 1°, 2°, 5°
STEPS_DEG = [0.1 / 60, 0.2 / 60, 0.5 / 60, 1 / 60, 2 / 60, 5 / 60, 10 / 60, 0.5, 1, 2, 5]


def tick_step(span_deg: float, max_ticks: int = 5) -> float:
    for s in STEPS_DEG:
        if span_deg / s <= max_ticks:
            return s
    return STEPS_DEG[-1]


def dm(v: float, pos: str, neg: str) -> str:
    """Degrees and decimal minutes: 7.44 -> 7°26.40'N."""
    a = abs(v)
    d = int(a)
    m = (a - d) * 60
    if m >= 59.995:
        d, m = d + 1, 0.0
    return f"{d}°{m:05.2f}'{pos if v >= 0 else neg}"


def ticks(lo: float, hi: float, max_ticks: int = 5) -> list[float]:
    s = tick_step(hi - lo, max_ticks)
    first = math.ceil(lo / s - 1e-9) * s
    out, v = [], first
    while v <= hi + 1e-12:
        out.append(round(v, 10))
        v += s
    return out


# ------------------------------------------------------------------ interactive maps (folium / Leaflet)

FRAME_CSS = """
<style>
.gf-frame{position:absolute;inset:0;pointer-events:none;z-index:650;box-sizing:border-box;
  border:18px solid rgba(255,255,255,.92);box-shadow:inset 0 0 0 1px #333;}
.gf-frame span{position:absolute;font:10px/1 Inter,Arial,sans-serif;color:#222;white-space:nowrap;}
.gf-frame .t{top:-14px;transform:translateX(-50%)} .gf-frame .b{bottom:-14px;transform:translateX(-50%)}
.gf-frame .l{left:-16px;transform:translate(-50%,-50%) rotate(-90deg)}
.gf-frame .r{right:-16px;transform:translate(50%,-50%) rotate(90deg)}
.leaflet-container .leaflet-top{top:18px}.leaflet-container .leaflet-bottom{bottom:18px}
.leaflet-container .leaflet-left{left:18px}.leaflet-container .leaflet-right{right:18px}
.gf-north{background:rgba(255,255,255,.9);border-radius:6px;padding:3px 5px 2px;box-shadow:0 1px 4px rgba(0,0,0,.3);
  font:bold 11px Arial,sans-serif;text-align:center;line-height:1;color:#111}
.leaflet-control-scale-line{background:rgba(255,255,255,.85)}
</style>
"""

FRAME_JS = """
(function(){
  var map = %(map)s;
  var STEPS = %(steps)s;
  function step(span){ for (var i=0;i<STEPS.length;i++){ if (span/STEPS[i] <= 5) return STEPS[i]; } return STEPS[STEPS.length-1]; }
  function dm(v,p,n){ var a=Math.abs(v), d=Math.floor(a), m=(a-d)*60; if (m>=59.995){d+=1;m=0;}
    return d+'\\u00b0'+(m<10?'0':'')+m.toFixed(2)+"'"+(v>=0?p:n); }
  var frame = L.DomUtil.create('div','gf-frame', map.getContainer());
  var lines = L.layerGroup().addTo(map);
  function draw(){
    lines.clearLayers(); frame.innerHTML='';
    var b = map.getBounds(), size = map.getSize();
    var sx = step(b.getEast()-b.getWest()), sy = step(b.getNorth()-b.getSouth());
    for (var x=Math.ceil(b.getWest()/sx)*sx; x<=b.getEast(); x+=sx){
      var px = map.latLngToContainerPoint([b.getCenter().lat, x]).x;
      if (px < 30 || px > size.x-30) continue;
      L.polyline([[b.getSouth(),x],[b.getNorth(),x]],{color:'#fff',weight:0.7,opacity:0.55,dashArray:'4 4',interactive:false}).addTo(lines);
      ['t','b'].forEach(function(c){ var s=L.DomUtil.create('span',c,frame); s.style.left=(px-18)+'px'; s.textContent=dm(x,'E','W'); });
    }
    for (var y=Math.ceil(b.getSouth()/sy)*sy; y<=b.getNorth(); y+=sy){
      var py = map.latLngToContainerPoint([y, b.getCenter().lng]).y;
      if (py < 30 || py > size.y-30) continue;
      L.polyline([[y,b.getWest()],[y,b.getEast()]],{color:'#fff',weight:0.7,opacity:0.55,dashArray:'4 4',interactive:false}).addTo(lines);
      ['l','r'].forEach(function(c){ var s=L.DomUtil.create('span',c,frame); s.style.top=(py-18)+'px'; s.textContent=dm(y,'N','S'); });
    }
  }
  map.on('moveend zoomend resize', draw);
  map.whenReady(function(){ setTimeout(draw, 50); });
  var North = L.Control.extend({options:{position:'bottomright'}, onAdd:function(){
    var d = L.DomUtil.create('div','gf-north');
    d.innerHTML = '<svg width="18" height="22" viewBox="0 0 18 22"><polygon points="9,1 16,20 9,15 2,20" fill="#111"/>'
                + '<polygon points="9,1 9,15 2,20" fill="#fff" stroke="#111" stroke-width="0.8"/></svg><div>N</div>';
    d.title = 'North'; return d; }});
  new North().addTo(map);
})();
"""


def add_frame(m):
    """Border with latitude/longitude labels, graticule lines and a north arrow on a folium map.
    The map should have control_scale=True for the scale bar."""
    import json

    from branca.element import Element, MacroElement
    from jinja2 import Template

    m.get_root().header.add_child(Element(FRAME_CSS))

    class _Frame(MacroElement):
        _template = Template("{% macro script(this, kwargs) %}" + FRAME_JS.replace("%(map)s", "{{ this._parent.get_name() }}")
                             .replace("%(steps)s", json.dumps(STEPS_DEG)) + "{% endmacro %}")

    f = _Frame()
    f._name = "GeoForestFrame"
    m.add_child(f)
    return m


# ------------------------------------------------------------------ static maps (matplotlib, UTM metres)

def nice_length(width_m: float) -> int:
    target = width_m / 5
    for v in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000):
        if v >= target:
            return v
    return 10000


def frame_axes(ax, grid, fontsize: float = 6.5):
    """Latitude/longitude ticks on the frame, a scale bar and a north arrow, for a map drawn in the grid's
    projected coordinates (metres)."""
    from pyproj import Transformer

    left, bottom, right, top = grid.bounds
    inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    fwd = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    lons, lats = inv.transform([left, right, left, right], [bottom, bottom, top, top])
    lon_lo, lon_hi, lat_lo, lat_hi = min(lons), max(lons), min(lats), max(lats)
    lat_mid = (lat_lo + lat_hi) / 2
    lon_mid = (lon_lo + lon_hi) / 2
    xt = [fwd.transform(x, lat_mid)[0] for x in ticks(lon_lo, lon_hi)]
    yt = [fwd.transform(lon_mid, y)[1] for y in ticks(lat_lo, lat_hi)]
    xl = [dm(x, "E", "W") for x in ticks(lon_lo, lon_hi)]
    yl = [dm(y, "N", "S") for y in ticks(lat_lo, lat_hi)]
    keep_x = [(p, t) for p, t in zip(xt, xl) if left < p < right]
    keep_y = [(p, t) for p, t in zip(yt, yl) if bottom < p < top]
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_xticks([p for p, _ in keep_x], [t for _, t in keep_x])
    ax.set_yticks([p for p, _ in keep_y], [t for _, t in keep_y])
    ax.tick_params(labelsize=fontsize, direction="in", length=3, top=True, right=True, labeltop=False, labelright=False)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    for p, _ in keep_x:
        ax.axvline(p, color="white", lw=0.4, alpha=0.5, ls=(0, (3, 3)))
    for p, _ in keep_y:
        ax.axhline(p, color="white", lw=0.4, alpha=0.5, ls=(0, (3, 3)))
    # scale bar (alternating black/white), bottom left
    w, h = right - left, top - bottom
    L = nice_length(w)
    x0, y0 = left + w * 0.04, bottom + h * 0.05
    bar = max(h * 0.012, 1)
    for i in range(4):
        ax.add_patch(__import__("matplotlib").patches.Rectangle((x0 + i * L / 4, y0), L / 4, bar,
                     facecolor="black" if i % 2 == 0 else "white", edgecolor="black", lw=0.5, zorder=5))
    for v in (0, L / 2, L):
        ax.text(x0 + v, y0 + bar * 1.8, f"{v:g}", ha="center", va="bottom", fontsize=fontsize - 0.5, zorder=5)
    ax.text(x0 + L + w * 0.01, y0 + bar / 2, "m", va="center", fontsize=fontsize - 0.5, zorder=5)
    # north arrow, top right
    nx, ny = right - w * 0.05, top - h * 0.17
    ax.annotate("", xy=(nx, top - h * 0.06), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="simple,head_width=0.7,head_length=0.9", color="black"), zorder=5)
    ax.text(nx, top - h * 0.05, "N", ha="center", va="bottom", fontsize=fontsize + 2, fontweight="bold", zorder=5)
    ax.text(x0, bottom + h * 0.02, "Coordinates: WGS 84", ha="left", va="center", fontsize=fontsize - 1.5,
            color="#333", zorder=5)
