"""Interactive Opta pitch for plotly (no extra dependency). Coordinates are native Opta 0-100 on both axes,
team attacking left -> right, y = 0 on the right touchline. The y axis is scaled so the pitch shows as 105 x 68 m."""
from __future__ import annotations
import numpy as np

SURFACE, LINE, GUIDE, INK, INK2 = '#fcfcfb', '#c3c2b7', '#e1e0d9', '#0b0b0b', '#52514e'
THIRDS = (100 / 3, 200 / 3)
LANE_EDGES = (21.1, 36.8, 63.2, 78.9)
LANE_NAMES = ('R wing', 'R half-space', 'Centre', 'L half-space', 'L wing')
LABEL_MARGIN = 20            # extra x range (Opta units) right of the pitch for lane labels
_RX, _RY = 9.15 / 105 * 100, 9.15 / 68 * 100          # 9.15 m radius in Opta x / y units

def _arc_path(cx, sign):
    """Penalty arc: the part of the 9.15 m circle around the spot that lies outside the box."""
    a0 = np.arccos((17 - 11.5) / _RX); a = np.linspace(-a0, a0, 30)
    xs = cx + sign * _RX * np.cos(a); ys = 50 + _RY * np.sin(a)
    return 'M ' + ' L '.join(f'{x:.2f},{y:.2f}' for x, y in zip(xs, ys))


def plotly_pitch(
    fig=None, title=None, thirds=True, lanes=False, lane_labels=False, half=False, height=600, line_color=LINE
):
    """Returns a plotly Figure with the pitch drawn underneath the data. Add traces in Opta coordinates.
    thirds / lanes draw the Step-1 zone guides; half=True shows only the own half (x 0-50).
    lane_labels: False, True (lane names) or {lane name: extra text}; labels sit in a margin OUTSIDE the pitch
    (right of the goal line) so they never cross pitch lines or data."""
    import plotly.graph_objects as go
    fig = fig or go.Figure()
    ln = dict(color=line_color, width=1.5)
    rect = lambda x0, y0, x1, y1: dict(type='rect', x0=x0, y0=y0, x1=x1, y1=y1, line=ln, layer='below')
    shapes = [
        rect(0, 0, 100, 100),
        dict(type='line', x0=50, y0=0, x1=50, y1=100, line=ln, layer='below'),
        dict(type='circle', x0=50 - _RX, y0=50 - _RY, x1=50 + _RX, y1=50 + _RY, line=ln, layer='below'),
        rect(0, 21.1, 17, 78.9),
        rect(83, 21.1, 100, 78.9),
        rect(0, 36.8, 5.8, 63.2),
        rect(94.2, 36.8, 100, 63.2),
        rect(-1.9, 45.2, 0, 54.8),
        rect(100, 45.2, 101.9, 54.8),
        dict(type='path', path=_arc_path(11.5, 1), line=ln, layer='below'),
        dict(type='path', path=_arc_path(88.5, -1), line=ln, layer='below'),
    ]
    for x in (11.5, 50, 88.5):
        shapes.append(
            dict(
                type='circle',
                x0=x - 0.35,
                y0=50 - 0.55,
                x1=x + 0.35,
                y1=50 + 0.55,
                line=ln,
                fillcolor=line_color,
                layer='below',
            )
        )
    guide = dict(color=GUIDE, width=1, dash='dash')
    if thirds: shapes += [dict(type='line', x0=x, y0=0, x1=x, y1=100, line=guide, layer='below') for x in THIRDS]
    if lanes: shapes += [dict(type='line', x0=0, y0=y, x1=100, y1=y, line=guide, layer='below') for y in LANE_EDGES]
    xr = [-3, 53] if half else [-3, 103]
    if lane_labels: xr = [xr[0], xr[1] + LABEL_MARGIN]
    fig.update_layout(
        shapes=shapes,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        font=dict(color=INK),
        height=height,
        margin=dict(l=10, r=10, t=60 if title else 20, b=10),
        title=dict(text=title, x=0.01, xanchor='left') if title else None,
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1),
        hoverlabel=dict(bgcolor='white'),
        xaxis=dict(range=xr, visible=False, constrain='domain'),
        yaxis=dict(range=[-3, 103], visible=False, scaleanchor='x', scaleratio=68 / 105, constrain='domain'),
    )
    if lane_labels:
        ys = np.r_[0, LANE_EDGES, 100]; extra = lane_labels if isinstance(lane_labels, dict) else {}
        x_lab = (50 if half else 100) + 4.5                      # just right of the goal (goal ends at x=101.9)
        for i, nm in enumerate(LANE_NAMES):
            txt = nm + (f'<br>{extra[nm]}' if extra.get(nm) else '')
            fig.add_annotation(
                x=x_lab,
                y=(ys[i] + ys[i + 1]) / 2,
                text=txt,
                showarrow=False,
                xanchor='left',
                align='left',
                font=dict(size=11, color=INK2),
            )
    return fig


def _mix(c0, c1, t):
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(u + (v - u) * t):02x}' for u, v in zip(a, b))

def add_lane_shading(fig, values, lo='#f2f7fd', hi='#86b6ef', x0=0, x1=100):
    """Shade the five lanes across the pitch by a value per lane ({lane name: value}); the higher the value, the darker
    the blue (linear from `lo` at 0 to `hi` at the largest value). Drawn under the pitch lines and the data. Light ramp
    on purpose, so blue markers on top stay readable."""
    vmax = max(values.values()) or 1; ys = np.r_[0, LANE_EDGES, 100]
    rects = [
        dict(
            type='rect',
            x0=x0,
            x1=x1,
            y0=ys[i],
            y1=ys[i + 1],
            fillcolor=_mix(lo, hi, values.get(nm, 0) / vmax),
            line=dict(width=0),
            layer='below',
        )
        for i, nm in enumerate(LANE_NAMES)
    ]
    # first in the list = drawn underneath the pitch lines. Assign the tuple directly: update_layout(shapes=[...])
    # merges the new list into the existing one element by element instead of replacing it, so the fills would be lost.
    fig.layout.shapes = tuple(rects) + tuple(fig.layout.shapes or ())
    return fig

def add_segments(fig, x0, y0, x1, y1, color, name, hover=None, width=1.2, opacity=.35, marker_size=6, visible=True):
    """Adds many start->end actions as ONE line trace (fast, zoomable) plus hoverable end markers.
    hover: list of strings shown on the end marker. Clicking the legend entry toggles lines and markers together."""
    import plotly.graph_objects as go
    x0, y0, x1, y1 = (np.asarray(v, float) for v in (x0, y0, x1, y1)); n = len(x0)
    xs = np.column_stack([x0, x1, np.full(n, np.nan)]).ravel()
    ys = np.column_stack([y0, y1, np.full(n, np.nan)]).ravel()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode='lines',
            line=dict(color=color, width=width),
            opacity=opacity,
            hoverinfo='skip',
            legendgroup=name,
            showlegend=False,
            visible=visible,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x1,
            y=y1,
            mode='markers',
            marker=dict(size=marker_size, color=color, line=dict(color=SURFACE, width=1)),
            name=f'{name} ({n})',
            legendgroup=name,
            text=hover,
            hovertemplate='%{text}<extra></extra>' if hover is not None else None,
            visible=visible,
        )
    )
    return fig

def add_points(fig, x, y, color, name, hover=None, size=9, symbol='circle', opacity=.9, filled=True):
    import plotly.graph_objects as go
    mk = dict(
        size=size,
        symbol=symbol if filled else symbol + '-open',
        color=color,
        opacity=opacity,
        line=dict(color=SURFACE if filled else color, width=1),
    )
    fig.add_trace(
        go.Scatter(
            x=np.asarray(x, float),
            y=np.asarray(y, float),
            mode='markers',
            marker=mk,
            name=f'{name} ({len(x)})',
            text=hover,
            hovertemplate='%{text}<extra></extra>' if hover is not None else None,
        )
    )
    return fig

def add_zone_heatmap(fig, x, y, x_edges, y_edges, colorscale='Blues', fmt='.0%', normalize=True):
    """Zone heatmap with arbitrary (uneven) bin edges, drawn as one rectangle trace per cell so lanes keep their true
    width."""
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    h, _, _ = np.histogram2d(
        np.asarray(x, float), np.asarray(y, float), bins=(np.asarray(x_edges, float), np.asarray(y_edges, float))
    )
    if normalize: h = h / max(h.sum(), 1)
    vmax = h.max() if h.max() > 0 else 1
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h[i, j]
            if v == 0: continue
            xa, xb, ya, yb = x_edges[i], x_edges[i + 1], y_edges[j], y_edges[j + 1]
            col = sample_colorscale(colorscale, [0.15 + 0.85 * v / vmax])[0]
            fig.add_trace(
                go.Scatter(
                    x=[xa, xb, xb, xa, xa],
                    y=[ya, ya, yb, yb, ya],
                    mode='lines',
                    fill='toself',
                    fillcolor=col,
                    opacity=0.85,
                    line=dict(color=SURFACE, width=2),
                    hoverinfo='text',
                    text=format(v, fmt),
                    showlegend=False,
                )
            )
            fig.add_annotation(x=(xa + xb) / 2, y=(ya + yb) / 2, text=format(v, fmt), showarrow=False,
                               font=dict(size=11, color='white' if v / vmax > .55 else INK))
    return fig


# ------------------------------------------------------------------ click scripts
# A figure can ask for a browser-side behaviour by listing it in layout.meta['gm_js']; gp.show (Jupyter) and the
# report attach the matching script. Plain fig.show() still works, just without the click behaviour.
LOSS_SEQUENCES_JS = r"""
(function(){
  // Only adds / deletes traces: no relayout, which can make plotly re-create the plot and drop these handlers.
  var gd = document.getElementById('{plot_id}');
  var M = gd.layout.meta || {}, S = M.seqs || {}, C = M.colors || {};
  var base = gd.data.length, cur = null, busy = false;
  var box = document.createElement('div');
  box.style.cssText = 'font-size:12px;line-height:1.5;color:#52514e;margin:2px 0 4px 8px;min-height:20px';
  gd.parentNode.insertBefore(box, gd.nextSibling);
  function esc(t){ return String(t).replace(/[&<>]/g, function(c){ return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c]; }); }
  function hint(){
    box.innerHTML = 'Click a yellow / red dot to replay the sequence from the loss to the shot '
      + '(arrow = pass, dotted line = carry, star = shot).';
  }
  function info(s){
    box.innerHTML = '<button type="button" style="font:inherit;font-size:12px;padding:0 8px;margin-right:8px;'
      + 'border:1px solid #c3c2b7;border-radius:4px;background:#fff;cursor:pointer">✕ clear</button>'
      + '<span style="color:#0b0b0b">' + esc(s.title) + '</span>';
    box.querySelector('button').onclick = function(){ clear(); };
  }
  function clear(){
    var n = gd.data.length, idx = [];
    for (var i = base; i < n; i++) idx.push(i);
    cur = null; hint();
    return idx.length ? Plotly.deleteTraces(gd, idx) : Promise.resolve();
  }
  function draw(k){
    var s = S[k]; if (!s) return Promise.resolve();
    var tr = [], px = [], py = [], pt = [], pn = [];
    s.actions.forEach(function(a, i){
      var col = a.side === 'team' ? C.team : C.opp, step = String(i + 1);
      if (a.k === 'pass' && a.x1 !== null){
        var c = a.ok ? col : '#898781';
        tr.push({x:[a.x0, a.x1], y:[a.y0, a.y1], mode:'lines+markers', line:{color:c, width:2},
                 marker:{symbol:'arrow', size:[0, 12], angleref:'previous', color:c}, hoverinfo:'none', showlegend:false});
      } else if (a.k === 'carry'){
        tr.push({x:[a.x0, a.x1], y:[a.y0, a.y1], mode:'lines', line:{color:col, width:2.5, dash:'dot'},
                 hoverinfo:'none', showlegend:false});
      } else if (a.k === 'shot'){
        var g = a.txt.indexOf('GOAL') >= 0;
        tr.push({x:[a.x0, 0], y:[a.y0, 50], mode:'lines', line:{color:g ? C.goal : C.shot, width:1.5, dash:'dash'},
                 hoverinfo:'none', showlegend:false});
        tr.push({x:[a.x0], y:[a.y0], mode:'markers', marker:{symbol:'star', size:18, color:g ? C.goal : C.shot,
                 line:{color:'#0b0b0b', width:1}}, hoverinfo:'none', showlegend:false});
      }
      if (a.x0 !== null){ px.push(a.x0); py.push(a.y0); pt.push(step + '. ' + a.txt); pn.push(step); }
    });
    tr.push({x:px, y:py, mode:'markers+text', text:pn, textposition:'top center', textfont:{size:10, color:'#0b0b0b'},
             marker:{size:7, color:'#ffffff', line:{color:'#0b0b0b', width:1}}, customdata:pt,
             hovertemplate:'%{customdata}<extra></extra>', name:'sequence', showlegend:false});
    cur = k; info(s);
    return Plotly.addTraces(gd, tr);
  }
  function run(f){ if (busy) return; busy = true; Promise.resolve(f()).then(function(){ busy = false; }, function(){ busy = false; }); }
  gd.on('plotly_click', function(ev){
    var p = ev.points && ev.points[0]; if (!p) return;
    if (p.curveNumber >= base){ run(clear); return; }          // click on the drawn sequence itself -> clear
    var k = p.customdata; if (typeof k !== 'string' || !S[k]) return;
    var again = (cur === k);
    run(function(){ return clear().then(function(){ if (!again) return draw(k); }); });
  });
  gd.on('plotly_doubleclick', function(){ if (cur !== null) run(clear); });
  document.addEventListener('keydown', function(ev){ if (ev.key === 'Escape' && cur !== null) run(clear); });
  hint();
})();
"""
SCRIPTS = {'loss_sequences': LOSS_SEQUENCES_JS}


def post_scripts(fig):
    """The browser scripts a figure asks for (layout.meta['gm_js']), for fig.show / fig.to_html(post_script=...)."""
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    return [SCRIPTS[k] for k in meta.get('gm_js', []) if k in SCRIPTS] or None


def show(fig, **kw):
    """fig.show() plus the figure's click behaviour (e.g. bu.fig_losses_map: click a dot to replay the sequence)."""
    return fig.show(post_script=post_scripts(fig), **kw)
