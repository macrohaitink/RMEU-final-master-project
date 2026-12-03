"""Display helpers for the game-model notebooks."""
from __future__ import annotations
import numpy as np
import pandas as pd

def show_table(df: pd.DataFrame, widths: dict | None = None, precision: int = 1):
    """Styled table with fixed column widths and wrapped text (no extra dependency).
    widths: {column: css width}, e.g. {'metric': '520px'}. The index is shown as is."""
    widths = {'metric': '520px'} if widths is None else widths
    sty = df.style.format(precision=precision).set_properties(**{'text-align': 'left', 'white-space': 'normal'})
    for col, w in widths.items():
        if col in df.columns:
            sty = sty.set_properties(subset=[col], **{'min-width': w, 'max-width': w})
    return sty

# ---------------------------------------------------------------- league-context infographic
_INK, _INK2, _MUTED, _GRID, _SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
_TEAM_C, _OTHER_C = '#2a78d6', '#c3c2b7'
SECTIONS = {'higher_better': 'Effectiveness: right = better',
            'lower_better': 'Effectiveness: right = better',
            'style': 'Style: neither end is better',
            'context': 'Context: shaped by the opponent and the game, not a skill'}

def _ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

def plot_league_context(tab, team, spec, title=None, subtitle=None, fmt=None, figsize=None):
    """Rank-strip infographic. tab: one row per team, one column per metric (e.g. bu.team_table(ep, D)).
    Under each strip: the team at each end with its value (worst | best, or lowest | highest).
    spec: list of dicts {col, label, kind, left, right} with kind in
      'higher_better' / 'lower_better'  -> axis oriented so right = better; rank shown as '4th best of 20'
      'style' / 'context'               -> axis low -> high, pole labels left/right; rank shown as position by value.
    Every team is a grey dot, TEAM is the blue dot with its value."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    try:
        from fmptool.gamemodel.core import display_name as name
    except ImportError:
        name = lambda t: t
    n_team = len(tab)
    groups = []
    for kind in ('higher_better', 'style', 'context'):
        rows = [s for s in spec if (s['kind'] in ('higher_better', 'lower_better')) == (kind == 'higher_better') and
                (kind == 'higher_better' or s['kind'] == kind)]
        if rows: groups.append((SECTIONS[kind], rows))
    n_rows = sum(len(r) for _, r in groups); n_head = len(groups)
    fig_h = figsize[1] if figsize else 1.55 + (0.38 if subtitle else 0) + 0.62 * n_rows + 0.82 * n_head + 0.15
    fig = plt.figure(figsize=(figsize[0] if figsize else 12, fig_h), facecolor=_SURF)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(fig_h, 0); ax.axis('off')
    X0, X1 = 36, 80                       # strip extent (axis units)
    y = 0.45
    ax.text(1.5, y, title or f'{name(team)}: league context', fontsize=16, fontweight='bold', color=_INK, va='top')
    y += 0.42
    if subtitle: ax.text(1.5, y, subtitle, fontsize=9.5, color=_INK2, va='top'); y += 0.38
    y += 0.25
    for head, rows in groups:
        ax.text(1.5, y, head.upper(), fontsize=9, fontweight='bold', color=_INK2, va='center')
        ax.plot([1.5, 98.5], [y + 0.2, y + 0.2], color=_GRID, lw=1)
        y += 0.62
        for s in rows:
            col, kind = s['col'], s['kind']
            v = tab[col].astype(float); tv = float(v[team])
            lo, hi = float(v.min()), float(v.max()); span = (hi - lo) or 1
            flip = kind == 'lower_better'
            pos = lambda val: X0 + (X1 - X0) * (((hi - val) if flip else (val - lo)) / span)
            # row label
            ax.text(1.5, y - 0.1, s['label'], fontsize=10.5, color=_INK, va='center')
            if s.get('note'): ax.text(1.5, y + 0.17, s['note'], fontsize=7.5, color=_MUTED, va='center')
            # strip
            ax.plot([X0, X1], [y, y], color=_GRID, lw=2, solid_capstyle='round', zorder=1)
            ax.scatter(
                [pos(val) for val in v.drop(team)],
                [y] * (n_team - 1),
                s=34,
                color=_OTHER_C,
                edgecolors=_SURF,
                linewidths=1,
                zorder=2,
            )
            ax.scatter([pos(tv)], [y], s=120, color=_TEAM_C, edgecolors=_SURF, linewidths=2, zorder=3)
            f = s.get('fmt', fmt or '{:.1f}')
            ax.text(
                pos(tv), y - 0.17, f.format(tv), fontsize=9, color=_TEAM_C, ha='center', va='bottom', fontweight='bold'
            )
            # pole labels + the team at each end of the strip: worst | best for effectiveness, lowest | highest
            # otherwise
            left, right = (s.get('left', ''), s.get('right', ''))
            if kind in ('higher_better', 'lower_better'): left, right = left or 'worst', right or 'best'
            t_left, t_right = (v.idxmax(), v.idxmin()) if flip else (v.idxmin(), v.idxmax())
            yl = y + 0.27; kw = dict(fontsize=7.5, va='center')
            col = lambda tm: _TEAM_C if tm == team else _INK2
            p = ax.text(X0, yl, f'{left}: ', color=_MUTED, ha='left', **kw)
            ax.annotate(
                f'{name(t_left)} {f.format(v[t_left])}',
                xy=(1, 0.5),
                xycoords=p,
                ha='left',
                color=col(t_left),
                fontweight='bold',
                **kw,
            )
            r = ax.text(
                X1,
                yl,
                f'{name(t_right)} {f.format(v[t_right])}',
                ha='right',
                color=col(t_right),
                fontweight='bold',
                **kw,
            )
            ax.annotate(f'{right}: ', xy=(0, 0.5), xycoords=r, ha='right', color=_MUTED, **kw)
            # rank
            if kind in ('higher_better', 'lower_better'):
                r = int(v.rank(ascending=flip, method='min')[team])
                ax.text(83, y, f'{_ordinal(r)} best', fontsize=10.5, fontweight='bold', color=_INK, va='center')
                ax.text(83, y + 0.24, f'of {n_team} teams', fontsize=7.5, color=_MUTED, va='center')
            else:
                r = int(v.rank(ascending=False, method='min')[team])
                ax.text(83, y, f'{_ordinal(r)} highest', fontsize=10.5, color=_INK2, va='center')
                ax.text(
                    83,
                    y + 0.24,
                    f'of {n_team}; league avg {f.format(v.mean())}',
                    fontsize=7.5,
                    color=_MUTED,
                    va='center',
                )
            y += 0.62
        y += 0.2
    handles = [Line2D([], [], marker='o', ls='', color=_TEAM_C, markersize=9, label=name(team)),
               Line2D([], [], marker='o', ls='', color=_OTHER_C, markersize=6, label='other teams')]
    fig.legend(
        handles=handles, loc='upper right', bbox_to_anchor=(0.985, 1 - 0.3 / fig_h), frameon=False, fontsize=9, ncol=2
    )
    return fig

def fig_league_context(tab, team, spec, title=None, subtitle=None, fmt=None, row_px=64):
    """Interactive (plotly) version of plot_league_context: same rows, sections and orientation rules.
    Hover any dot for team, value and rank. Effectiveness rows: right = better; style / context rows: low -> high."""
    import plotly.graph_objects as go
    try:
        from fmptool.gamemodel.core import display_name as name
    except ImportError:
        name = lambda t: t
    n_team = len(tab)
    groups = []
    for kind in ('higher_better', 'style', 'context'):
        rows = [s for s in spec if (s['kind'] in ('higher_better', 'lower_better')) == (kind == 'higher_better') and
                (kind == 'higher_better' or s['kind'] == kind)]
        if rows: groups.append((SECTIONS[kind], rows))
    XL, X0, X1, XR = -0.78, 0.0, 1.0, 1.06          # label column, strip, rank column (x data units)
    fig = go.Figure(); shapes = []; ann = []
    ox, oy, otext, tx, ty, ttext, tlab = [], [], [], [], [], [], []
    y = 0.0
    for head, rows in groups:
        ann.append(
            dict(
                x=XL,
                y=y,
                text=f'<b>{head.upper()}</b>',
                xanchor='left',
                yanchor='middle',
                font=dict(size=11, color=_INK2),
            )
        )
        shapes.append(dict(type='line', x0=XL, x1=1.42, y0=y + .32, y1=y + .32, line=dict(color=_GRID, width=1)))
        y += 1.0
        for s in rows:
            col, kind = s['col'], s['kind']
            v = tab[col].astype(float); f = s.get('fmt', fmt or '{:.1f}')
            lo, hi = float(v.min()), float(v.max()); span = (hi - lo) or 1
            flip = kind == 'lower_better'
            pos = lambda val: (hi - val) / span if flip else (val - lo) / span
            eff = kind in ('higher_better', 'lower_better')
            rk = v.rank(ascending=flip, method='min') if eff else v.rank(ascending=False, method='min')
            rk_word = 'best' if eff else 'highest'
            def hover(tm):
                return (
                    f'<b>{name(tm)}</b><br>{s["label"]}: <b>{f.format(v[tm])}</b><br>{_ordinal(int(rk[tm]))} {rk_word} '
                    f'of {n_team}'
                    f' · league avg {f.format(v.mean())}'
                )
            for tm in v.index:
                if tm == team:
                    tx.append(pos(v[tm]))
                    ty.append(y)
                    ttext.append(hover(tm))
                    tlab.append(f.format(v[tm]))
                else:
                    ox.append(pos(v[tm]))
                    oy.append(y)
                    otext.append(hover(tm))
            shapes.append(dict(type='line', x0=X0, x1=X1, y0=y, y1=y, line=dict(color=_GRID, width=3), layer='below'))
            # row label + note
            ann.append(
                dict(
                    x=XL, y=y - 0.08, text=s['label'], xanchor='left', yanchor='middle', font=dict(size=13, color=_INK)
                )
            )
            if s.get('note'):
                ann.append(
                    dict(
                        x=XL,
                        y=y + 0.3,
                        text=s['note'],
                        xanchor='left',
                        yanchor='middle',
                        font=dict(size=10, color=_MUTED),
                    )
                )
            # ends: worst | best (or lowest | highest) with team + value
            left, right = s.get('left', ''), s.get('right', '')
            if eff: left, right = left or 'worst', right or 'best'
            t_left, t_right = (v.idxmax(), v.idxmin()) if flip else (v.idxmin(), v.idxmax())
            c = lambda tm: _TEAM_C if tm == team else _INK2
            ann.append(
                dict(
                    x=X0,
                    y=y + 0.34,
                    xanchor='left',
                    yanchor='middle',
                    font=dict(size=10, color=_MUTED),
                    text=f'{left}: <b><span style="color:{c(t_left)}">{name(t_left)} {f.format(v[t_left])}</span></b>',
                )
            )
            ann.append(
                dict(
                    x=X1,
                    y=y + 0.34,
                    xanchor='right',
                    yanchor='middle',
                    font=dict(size=10, color=_MUTED),
                    text=f'{right}: <b><span style="color:{c(t_right)}">{name(t_right)} '
                         f'{f.format(v[t_right])}</span></b>',
                )
            )
            # rank column
            r = int(rk[team])
            ann.append(
                dict(
                    x=XR,
                    y=y - 0.08,
                    xanchor='left',
                    yanchor='middle',
                    text=f'<b>{_ordinal(r)} {rk_word}</b>' if eff else f'{_ordinal(r)} {rk_word}',
                    font=dict(size=13, color=_INK if eff else _INK2),
                )
            )
            ann.append(dict(x=XR, y=y + .26, xanchor='left', yanchor='middle', font=dict(size=10, color=_MUTED),
                            text=f'of {n_team} teams' if eff else f'of {n_team}; league avg {f.format(v.mean())}'))
            y += 1.0
        y += 0.35
    fig.add_trace(
        go.Scatter(
            x=ox,
            y=oy,
            mode='markers',
            name='other teams',
            text=otext,
            hovertemplate='%{text}<extra></extra>',
            marker=dict(size=10, color=_OTHER_C, line=dict(color=_SURF, width=1.5)),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tx,
            y=ty,
            mode='markers+text',
            name=name(team),
            text=tlab,
            customdata=ttext,
            hovertemplate='%{customdata}<extra></extra>',
            textposition='top center',
            textfont=dict(size=11, color=_TEAM_C),
            marker=dict(size=16, color=_TEAM_C, line=dict(color=_SURF, width=2)),
        )
    )
    for a in ann: a.update(showarrow=False, xref='x', yref='y')
    head = f'<b>{title or name(team) + ": league context"}</b>' + (
        f'<br><span style="font-size:12px;color:{_INK2}">{subtitle}</span>' if subtitle else ''
    )
    fig.update_layout(
        shapes=shapes,
        annotations=ann,
        height=int(140 + row_px * y),
        plot_bgcolor=_SURF,
        paper_bgcolor=_SURF,
        font=dict(
            color=_INK, family='-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif'
        ),
        title=dict(text=head, x=0.01, xanchor='left', font=dict(size=18)),
        margin=dict(l=10, r=10, t=90, b=10),
        xaxis=dict(range=[XL - 0.02, 1.42], visible=False, fixedrange=True),
        yaxis=dict(range=[y - 0.2, -0.6], visible=False, fixedrange=True),
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1),
        hoverlabel=dict(bgcolor='white'),
        hovermode='closest',
    )
    return fig

# ---------------------------------------------------------------- two-axis profile map (percentile ranks)
def composite_scores(tab, spec):
    """Composite index per team: mean of z-scores of the listed metrics, each multiplied by its sign (+1 = higher is
    more of the quality, -1 = lower is more). Returns (score, percentile rank 0-100 within the league, per-metric
    z-scores)."""
    z = pd.DataFrame({c: s * (tab[c] - tab[c].mean()) / (tab[c].std(ddof=0) or 1) for c, s in spec})
    score = z.mean(axis=1)
    pct = (score.rank(method='average') - 1) / (len(score) - 1) * 100
    return score, pct, z

def _img_uri(path):
    import base64
    mime = 'image/svg+xml' if str(path).lower().endswith('.svg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(open(path, 'rb').read()).decode()

RING_PX = 66                 # diameter (px) of the ring highlighting the team's logo in fig_profile_map
QUADRANT_COLORS = {'tr': '#2a78d6', 'tl': '#1baf7a', 'br': '#eb6834', 'bl': '#898781'}


def fig_profile_map(
    tab,
    team,
    x,
    y,
    title=None,
    subtitle=None,
    quadrants=None,
    logos=None,
    labels=None,
    height=790,
    footnote=True,
    boxes=False,
):
    """Two-axis map of all teams, each axis a composite index shown as a league percentile (0-100), dashed lines at 50,
    quadrant labels as coloured pills in the outer corners (boxes=True adds the corner zones, ballity.com style). x / y:
    (axis name, [(metric column, +1/-1), ...]). quadrants: {'tr'|'tl'|'br'|'bl': label}. logos: {team: image path}
    (teams without a logo get a dot). labels: {metric column: readable name} for the hover breakdown."""
    import plotly.graph_objects as go
    try:
        from fmptool.gamemodel.core import display_name as name
    except ImportError:
        name = lambda t: t
    logos = logos or {}; labels = labels or {}
    (xn, xs), (yn, ys) = x, y
    _, xp, xz = composite_scores(tab, xs); _, yp, yz = composite_scores(tab, ys)
    fig = go.Figure(); shapes = []; ann = []
    # quadrant labels as coloured pills in the outer corners of the plot; boxes=True also draws the corner zones (60-100
    # / 0-40)
    zones = {'tr': (60, 102, 60, 102), 'tl': (-2, 40, 60, 102), 'br': (60, 102, -2, 40), 'bl': (-2, 40, -2, 40)}
    corners = {'tr': (103, 109, 'right'), 'tl': (-3, 109, 'left'), 'br': (103, -8, 'right'), 'bl': (-3, -8, 'left')}
    for k, lab in (quadrants or {}).items():
        col = QUADRANT_COLORS[k]
        if boxes:
            x0, x1, y0, y1 = zones[k]
            shapes.append(
                dict(
                    type='rect',
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    line=dict(color=col, width=2),
                    fillcolor=col,
                    opacity=0.07,
                    layer='below',
                )
            )
            shapes.append(
                dict(
                    type='rect',
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    line=dict(color=col, width=2),
                    fillcolor='rgba(0,0,0,0)',
                    layer='below',
                )
            )
        cx, cy, xa = corners[k]
        ann.append(dict(x=cx, y=cy, text=f'<b>{lab.upper()}</b>', showarrow=False, font=dict(size=11, color='white'),
                        bgcolor=col, borderpad=5, xanchor=xa, yanchor='middle'))
    for v in (50,):
        shapes.append(
            dict(type='line', x0=v, x1=v, y0=-2, y1=102, line=dict(color=_MUTED, width=1, dash='dash'), layer='below')
        )
        shapes.append(
            dict(type='line', x0=-2, x1=102, y0=v, y1=v, line=dict(color=_MUTED, width=1, dash='dash'), layer='below')
        )
    def breakdown(t, zs, spec):
        return '<br>'.join(f'  {labels.get(c, c)}: {tab.loc[t, c]:.{2 if "xg" in c.lower() else 1}f}' for c, _ in spec)
    hov = [
        f'<b>{name(t)}</b><br>{xn}: {xp[t]:.0f} (league percentile)<br>{breakdown(t, xz, xs)}<br>{yn}: '
        f'{yp[t]:.0f}<br>{breakdown(t, yz, ys)}'
        for t in tab.index
    ]
    # label side: left of the dot near the right edge, otherwise right
    pos = ['middle left' if xp[t] > 80 else 'middle right' for t in tab.index]
    is_team = np.array([t == team for t in tab.index]); has_logo = np.array([t in logos for t in tab.index])
    dots = ~has_logo
    fig.add_trace(
        go.Scatter(
            x=xp[dots],
            y=yp[dots],
            mode='markers+text',
            text=[name(t) for t in tab.index[dots]],
            textposition=[p for p, d in zip(pos, dots) if d],
            textfont=dict(size=12, color=[_TEAM_C if t == team else _INK for t in tab.index[dots]]),
            marker=dict(
                size=[16 if t == team else 11 for t in tab.index[dots]],
                color=[_TEAM_C if t == team else _OTHER_C for t in tab.index[dots]],
                line=dict(color='white', width=2),
            ),
            hovertext=[h for h, d in zip(hov, dots) if d],
            hoverinfo='text',
            showlegend=False,
        )
    )
    if team in logos:  # blue ring behind the team's logo (same highlight as the league scatters in progression)
        fig.add_trace(
            go.Scatter(
                x=[xp[team]],
                y=[yp[team]],
                mode='markers',
                marker=dict(size=RING_PX, color='rgba(42,120,214,.10)', line=dict(color=_TEAM_C, width=2)),
                hoverinfo='skip',
                showlegend=False,
            )
        )
    imgs = []
    for t in tab.index[has_logo]:
        sz = 8.5 if t == team else 6.5          # data units (axis spans ~108)
        imgs.append(
            dict(
                source=_img_uri(logos[t]),
                xref='x',
                yref='y',
                x=xp[t],
                y=yp[t],
                sizex=sz,
                sizey=sz,
                xanchor='center',
                yanchor='middle',
                layer='above',
            )
        )
    if has_logo.any():  # invisible markers carry the hover for logo teams (logo only, no name label)
        fig.add_trace(
            go.Scatter(
                x=xp[has_logo],
                y=yp[has_logo],
                mode='markers',
                marker=dict(size=34, color='rgba(0,0,0,0)'),
                hovertext=[h for h, l in zip(hov, has_logo) if l],
                hoverinfo='text',
                showlegend=False,
            )
        )
    if footnote:  # how the two composite indices are built (auto from the specs, or custom text)
        n = len(tab)
        comp = lambda spec: ', '.join(labels.get(c, c) + (' (inverted)' if s < 0 else '') for c, s in spec)
        txt = (
            footnote
            if isinstance(footnote, str)
            else (
                '<b>How the indices are built:</b> each metric becomes a z-score (team value minus the league mean, in '
                'league standard deviations; '
                '"inverted" = a lower value counts as more).<br>'
                f'The z-scores are averaged per axis and the average is ranked 0-100 among the {n} teams (50 = league '
                'midpoint).<br>'
                f'<b>{xn}</b> = {comp(xs)}.<br><b>{yn}</b> = {comp(ys)}.'
            )
        )
        ann.append(
            dict(
                x=0,
                y=-0.13,
                xref='paper',
                yref='paper',
                xanchor='left',
                yanchor='top',
                align='left',
                showarrow=False,
                text=txt,
                font=dict(size=11, color=_INK2),
            )
        )
    head = f'<b>{title or xn + " vs " + yn}</b>' + (
        f'<br><span style="font-size:12px;color:{_INK2}">{subtitle}</span>' if subtitle else ''
    )
    fig.update_layout(
        shapes=shapes,
        annotations=ann,
        images=imgs,
        height=height,
        plot_bgcolor=_SURF,
        paper_bgcolor=_SURF,
        font=dict(
            color=_INK, family='-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif'
        ),
        title=dict(text=head, x=0.01, xanchor='left', font=dict(size=18)),
        margin=dict(l=70, r=30, t=90, b=150 if footnote else 60),
        xaxis=dict(
            range=[-5, 105],
            dtick=20,
            showgrid=False,
            zeroline=False,
            title=dict(text=f'<b>{xn.upper()} →</b>', font=dict(size=13)),
            tickfont=dict(color=_MUTED),
        ),
        yaxis=dict(
            range=[-12, 113],
            dtick=20,
            showgrid=False,
            zeroline=False,
            title=dict(text=f'<b>{yn.upper()} →</b>', font=dict(size=13)),
            tickfont=dict(color=_MUTED),
        ),
        hoverlabel=dict(bgcolor='white'),
    )
    return fig
