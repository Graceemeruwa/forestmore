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
  border:24px solid #fff;box-shadow:inset 0 0 0 1.5px #111;}
.gf-frame span{position:absolute;font:600 12px/1 Inter,Arial,sans-serif;color:#000;white-space:nowrap;}
.gf-frame .t{top:-18px;transform:translateX(-50%)} .gf-frame .b{bottom:-18px;transform:translateX(-50%)}
.gf-frame .l{left:-12px;transform:translate(-50%,-50%) rotate(-90deg)}
.gf-frame .r{right:-12px;transform:translate(50%,-50%) rotate(90deg)}
.gf-framed .leaflet-top{top:24px}.gf-framed .leaflet-bottom{bottom:24px}
.gf-framed .leaflet-left{left:24px}.gf-framed .leaflet-right{right:24px}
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
  var COORDS = %(coords)s;
  var frame = null, lines = L.layerGroup().addTo(map);
  if (COORDS){ frame = L.DomUtil.create('div','gf-frame', map.getContainer()); L.DomUtil.addClass(map.getContainer(),'gf-framed'); }
  function draw(){
    if (!COORDS) return;
    lines.clearLayers(); frame.innerHTML='';
    var b = map.getBounds(), size = map.getSize();
    var sx = step(b.getEast()-b.getWest()), sy = step(b.getNorth()-b.getSouth());
    for (var x=Math.ceil(b.getWest()/sx)*sx; x<=b.getEast(); x+=sx){
      var px = map.latLngToContainerPoint([b.getCenter().lat, x]).x;
      if (px < 30 || px > size.x-30) continue;
      L.polyline([[b.getSouth(),x],[b.getNorth(),x]],{color:'#fff',weight:0.7,opacity:0.55,dashArray:'4 4',interactive:false}).addTo(lines);
      ['t','b'].forEach(function(c){ var s=L.DomUtil.create('span',c,frame); s.style.left=(px-24)+'px'; s.textContent=dm(x,'E','W'); });
    }
    for (var y=Math.ceil(b.getSouth()/sy)*sy; y<=b.getNorth(); y+=sy){
      var py = map.latLngToContainerPoint([y, b.getCenter().lng]).y;
      if (py < 30 || py > size.y-30) continue;
      L.polyline([[y,b.getWest()],[y,b.getEast()]],{color:'#fff',weight:0.7,opacity:0.55,dashArray:'4 4',interactive:false}).addTo(lines);
      ['l','r'].forEach(function(c){ var s=L.DomUtil.create('span',c,frame); s.style.top=(py-24)+'px'; s.textContent=dm(y,'N','S'); });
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


def add_frame(m, coordinates: bool = True):
    """North arrow on a folium map and, with coordinates=True, a border with latitude/longitude labels and
    graticule lines. The map should have control_scale=True for the scale bar."""
    import json

    from branca.element import Element, MacroElement
    from jinja2 import Template

    m.get_root().header.add_child(Element(FRAME_CSS))

    class _Frame(MacroElement):
        _template = Template("{% macro script(this, kwargs) %}" + FRAME_JS.replace("%(map)s", "{{ this._parent.get_name() }}")
                             .replace("%(steps)s", json.dumps(STEPS_DEG))
                             .replace("%(coords)s", "true" if coordinates else "false") + "{% endmacro %}")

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


def frame_axes(ax, grid, fontsize: float = 6.5, coordinates: bool = True, pad: float = 0.05):
    """A scale bar and a north arrow below the map (outside it, so nothing covers the data) and, with
    coordinates=True, latitude/longitude ticks on the frame. The map is drawn in the grid's projected
    coordinates (metres); the view is padded by `pad` of its size so the frame never cuts the site."""
    from pyproj import Transformer

    left, bottom, right, top = grid.bounds
    w, h = right - left, top - bottom
    left, right, bottom, top = left - pad * w, right + pad * w, bottom - pad * h, top + pad * h
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    if coordinates:
        inv = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
        fwd = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
        lons, lats = inv.transform([left, right, left, right], [bottom, bottom, top, top])
        lon_lo, lon_hi, lat_lo, lat_hi = min(lons), max(lons), min(lats), max(lats)
        lat_mid, lon_mid = (lat_lo + lat_hi) / 2, (lon_lo + lon_hi) / 2
        tx, ty = ticks(lon_lo, lon_hi, 4), ticks(lat_lo, lat_hi, 4)
        keep_x = [(p, t) for p, t in zip([fwd.transform(x, lat_mid)[0] for x in tx], [dm(x, "E", "W") for x in tx])
                  if left < p < right]
        keep_y = [(p, t) for p, t in zip([fwd.transform(lon_mid, y)[1] for y in ty], [dm(y, "N", "S") for y in ty])
                  if bottom < p < top]
        _ticks(ax, keep_x, keep_y, fontsize)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    _furniture(ax, right - left, fontsize, coordinates)


def _ticks(ax, keep_x, keep_y, fontsize):
    ax.set_xticks([p for p, _ in keep_x], [t for _, t in keep_x])
    ax.set_yticks([p for p, _ in keep_y], [t for _, t in keep_y])
    ax.tick_params(labelsize=fontsize, direction="in", length=3, top=True, right=True, labeltop=False, labelright=False)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")
    for p, _ in keep_x:
        ax.axvline(p, color="white", lw=0.4, alpha=0.5, ls=(0, (3, 3)))
    for p, _ in keep_y:
        ax.axhline(p, color="white", lw=0.4, alpha=0.5, ls=(0, (3, 3)))


def _furniture(ax, width_m, fontsize, coordinates):
    """Scale bar (bottom left) and north arrow (bottom right), both just below the map frame."""
    import matplotlib.patches as mp
    from matplotlib.transforms import blended_transform_factory

    tr = blended_transform_factory(ax.transData, ax.transAxes)
    x_left = ax.get_xlim()[0]
    L = nice_length(width_m)
    y = -0.085 if coordinates else -0.04
    bar = 0.018
    for i in range(4):
        ax.add_patch(mp.Rectangle((x_left + i * L / 4, y), L / 4, bar, transform=tr, clip_on=False,
                                  facecolor="black" if i % 2 == 0 else "white", edgecolor="black", lw=0.5))
    for v in (0, L / 2, L):
        ax.text(x_left + v, y - 0.008, f"{v:g}", transform=tr, ha="center", va="top", fontsize=fontsize - 0.5,
                clip_on=False)
    ax.text(x_left + L * 1.04, y + bar / 2, "m", transform=tr, va="center", fontsize=fontsize - 0.5, clip_on=False)
    ax.annotate("", xy=(0.985, y + 0.02), xytext=(0.985, y - 0.045), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="simple,head_width=0.6,head_length=0.8", color="black"),
                annotation_clip=False)
    ax.text(0.955, y - 0.012, "N", transform=ax.transAxes, ha="center", va="center", fontsize=fontsize + 1.5,
            fontweight="bold", clip_on=False)
