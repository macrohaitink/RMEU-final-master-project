"""Phase 1.2 - progression (middle third). Metrics for any TEAM, league context, plotly figures, middle-third passing
network and the report chapter. Same conventions as buildup: set-piece sequences and the first 10 s after an
open-play regain (attacking transition) are excluded; every team attacks left -> right in its own events.

Assumptions (draft, 21 Nov 2026):
- The middle third is a fixed pitch zone (33.3 <= x < 66.7). Without tracking data we do not know where the opponent's
  lines are, so 'progression' is not measured relative to the opponent's block (stated as a limit, not modelled).
- Possession value = open-play xG only: set-piece shots and penalties are left out (the shots table flags penalties
  with q_penalty, NOT with sp). A shot is credited to the LAST middle-third episode of its sequence before the shot,
  so one shot is never counted twice when the ball goes back and forth across the third lines."""
from __future__ import annotations
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc
from fmptool.gamemodel import buildup as bu

LOSS_WINDOW_S = 15.0       # opponent open-play shot within this many seconds of a middle-third loss
BOX_X, BOX_Y = 83.0, (21.1, 78.9)
C, ROLE_ABBR = bu.C, bu.ROLE_ABBR
ENTRY_ORDER = ['short pass', 'long pass', 'carry', 'second ball']
OUT_ORDER = ENTRY_ORDER + ['shot', 'back to own third', 'kept (stoppage)', 'lost']
OUT_COL = dict(zip(OUT_ORDER, [C['blue'], C['orange'], C['aqua'], C['yellow'], '#7b5ea7', '#9fbfe8', '#c3c2b7',
                               C['red']]))
ENTRY_COL = {k: OUT_COL[k] for k in ENTRY_ORDER}


def _in_box(x, y): return (x >= BOX_X) & (y >= BOX_Y[0]) & (y <= BOX_Y[1])


# ------------------------------------------------------------------ episodes
def progression_episodes(D, include_transition=False):
    """One row per progression episode = consecutive own-team touches in the middle third inside one sequence
    (set-piece sequences excluded; first 10 s after an open-play regain excluded unless include_transition).
    Computed for every team so the same table gives league context. Outcome = what happened right after the last
    middle-third touch: final-third entry (short pass / long pass / carry / second ball), back to own third, shot,
    lost, or kept (stoppage)."""
    t, s, sh = D['touches'], D['seqs'], D['shots']
    o = t[t.own & ~t.set_piece].copy()
    o['mid'] = (o.x >= gc.THIRD1) & (o.x < gc.THIRD2) & (include_transition | ~o.transition)
    g = o.groupby('seq_id')
    o['ep_start'] = o.mid & ~g.mid.shift(1, fill_value=False)
    o['ep_id'] = np.where(o.mid, o.ep_start.cumsum(), -1)
    o['is_first'] = g.cumcount() == 0
    o['prev_trans'] = g.transition.shift(1, fill_value=False)
    o['prev_x'] = g.x.shift(1)
    lok_all = (o.typeId == 1) & (o.outcome == 1)
    box = _in_box(o.x, o.y) | (lok_all & _in_box(o.q_end_x, o.q_end_y))
    o['box_later'] = box[::-1].astype(int).groupby(o.seq_id[::-1]).cummax()[::-1].astype(bool)  # this or later touch
    nx = g[['x', 'y', 'playerId', 'playerName', 'role']].shift(-1).add_prefix('n_')
    o = o.join(nx)
    b = o[o.mid]
    gb = b.groupby('ep_id')
    F_raw = gb.head(1)
    F = F_raw.set_index('ep_id')
    L = gb.tail(1).set_index('ep_id')
    ep = pd.DataFrame(
        {
            'seq_id': F.seq_id, 'poss_id': F.poss_id, 'match_id': F.match_id, 'mcode': F.mcode, 'grp': F.grp,
            'team': F.team, 'opp': F.opp, 'is_home': F.is_home, 'gd': F.gd, 'men_diff': F.men_diff,
            'minute': F.minute, 'clock': F.clock, 'periodId': F.periodId, 't_start': F.tsec, 't_last': L.tsec,
            'x_start': F.x, 'y_start': F.y, 'n_touch': gb.size(), 'n_pass': (b.typeId == 1).groupby(b.ep_id).sum(),
            'last_player': L.playerName,
        }
    )
    ep['dur'] = ep.t_last - ep.t_start
    ep['state'] = gc.state_label(ep.gd)
    seq_start = s.start_type.reindex(F.seq_id).values
    ep['start_kind'] = np.select(
        [F.is_first, F.prev_trans, F.prev_x < gc.THIRD1], [seq_start, 'after transition', 'from own third'],
        'dropped from final third')
    # ---- outcome
    has = L.n_x.notna(); lpass = L.typeId == 1; lok = lpass & (L.outcome == 1)
    longb = lpass & (L.q_long_ball | L.q_launch)
    diff = L.playerId != L.n_playerId
    pass_in = lok & (L.q_end_x >= gc.THIRD2)                 # completed pass that ends in the final third
    adv = has & ~pass_in & (L.n_x >= gc.THIRD2)              # next own touch is in the final third
    carry_recv = adv & lok                                   # pass received in the middle third, receiver carried over
    carry_own = adv & ~lok & ~diff                           # same player (take-on, touch) carries over the line
    end_type = s.end_type.reindex(F.seq_id).values
    ep['outcome'] = np.select(
        [pass_in & longb, pass_in, carry_recv | carry_own, adv, L.typeId.isin(list(gc.SHOTS)),
         has & (L.n_x < gc.THIRD1), np.isin(end_type, ['turnover', 'stop_lost'])],
        ['long pass', 'short pass', 'carry', 'second ball', 'shot', 'back to own third', 'lost'], 'kept (stoppage)')
    ep['entered'] = ep.outcome.isin(ENTRY_ORDER)
    ep['lost'] = ep.outcome == 'lost'
    ep['box_after'] = L.box_later.values                     # the sequence reaches the box (touch or completed pass)
    # ---- entry geometry: from -> to, lane where the action crosses x = 66.7
    ep['from_x'] = np.where(carry_recv, L.q_end_x, L.x); ep['from_y'] = np.where(carry_recv, L.q_end_y, L.y)
    ep['to_x'] = np.where(pass_in, L.q_end_x, L.n_x); ep['to_y'] = np.where(pass_in, L.q_end_y, L.n_y)
    w = ((gc.THIRD2 - ep.from_x) / (ep.to_x - ep.from_x).replace(0, np.nan)).clip(0, 1).fillna(1)
    ep['cross_y'] = ep.from_y + w * (ep.to_y - ep.from_y)
    ep['entry_lane'] = pd.Series(gc.lane(ep.cross_y.fillna(50)), index=ep.index).where(ep.entered)
    nxt_acts = (carry_recv | (adv & diff)).values             # receiver carry / second ball: the next player is credited
    ep['entry_player'] = np.where(ep.entered, np.where(nxt_acts, L.n_playerName, L.playerName), None)
    ep['entry_role'] = np.where(ep.entered, np.where(nxt_acts, L.n_role, L.role), None)
    ep['receiver'] = np.where(pass_in, L.n_playerName, None)
    # ---- what came after: open-play xG credited to the last episode of the sequence before each shot
    op = sh[~sh.sp & ~sh.q_penalty].join(t[['seq_id', 'set_piece']])
    op = op[~op.set_piece.astype(bool)]
    E = pd.DataFrame({'ep_id': F.index.values, 'seq_id': F.seq_id.values, 'row0': F_raw.index.values}).sort_values('row0')
    S = op[['seq_id', 'xg', 'goal']].rename_axis('row').reset_index().sort_values('row')
    m = pd.merge_asof(S, E, left_on='row', right_on='row0', by='seq_id', direction='backward').dropna(subset=['ep_id'])
    ep['xg_after'] = m.groupby('ep_id').xg.sum().reindex(ep.index).fillna(0)
    ep['shot_after'] = m.groupby('ep_id').size().reindex(ep.index).fillna(0) > 0
    ep['goal_after'] = m.groupby('ep_id').goal.sum().reindex(ep.index).fillna(0)
    # ---- losses: where the team last had it, and opponent open-play shots within LOSS_WINDOW_S
    ep['loss_x'] = np.where(lpass & ~lok, L.q_end_x, L.x); ep['loss_y'] = np.where(lpass & ~lok, L.q_end_y, L.y)
    ep['last_type'] = L.typeId.map(bu.ACTION_NAMES).fillna('other').values
    ep.loc[longb.values, 'last_type'] = 'long pass'
    osh = sh[~sh.sp & ~sh.q_penalty]
    k = osh.mcode * 2 + osh.is_home; qk = ep.mcode * 2 + ~ep.is_home
    for col, wts in (('opp_shot_after', None), ('opp_xg_after', osh.xg), ('opp_goal_after', osh.goal)):
        ep[col] = gc.sum_in_windows(k, osh.tsec, qk, ep.t_last, ep.t_last + LOSS_WINDOW_S, wts) * ep.lost
    return ep


def progressive_actions(D, include_transition=False):
    """Progressive passes (completed) and progressive carries that START in the middle third, open play only.
    Progressive = >= 25% and >= 5 m closer to goal (gc.is_progressive)."""
    t, c = D['touches'], D['carries']
    ph = ['progression'] + (['att_transition'] if include_transition else [])
    mid = lambda x: (x >= gc.THIRD1) & (x < gc.THIRD2)
    p = t[t.own & t.phase.isin(ph) & mid(t.x) & (t.typeId == 1) & (t.outcome == 1)]
    p = p[gc.is_progressive(p.x, p.y, p.q_end_x, p.q_end_y)]
    cc = c[c.phase.isin(ph) & mid(c.x) & c.progressive]
    cols = ['team', 'match_id', 'playerName', 'role', 'clock', 'x', 'y', 'end_x', 'end_y']
    a = p.assign(end_x=p.q_end_x, end_y=p.q_end_y)[cols].assign(kind='pass')
    b = cc.assign(role=t.role.reindex(cc.index).values)[cols].assign(kind='carry')
    out = pd.concat([a, b])
    out['into_final_third'] = out.end_x >= gc.THIRD2
    return out


# ------------------------------------------------------------------ league tables
METRIC_LABELS = {
    'episodes_pm': 'Progression episodes per match (open-play possession in the middle third; set pieces and first '
                   '10 s after a regain excluded)',
    'touches_pm': 'Own touches per match in middle-third episodes',
    'passes_per_episode': 'Average passes per episode inside the middle third',
    'sec_per_episode': 'Average seconds from first to last middle-third action of an episode',
    'back_pct': '% of episodes where the ball goes back into the own third (recycling)',
    'entry_pct': '% of episodes that enter the final third with control (pass, carry or second ball kept)',
    'box_after_pct': '% of episodes whose sequence later reaches the penalty box (touch or completed pass)',
    'lost_pct': '% of episodes that end with the ball lost',
    'lost_pm': 'Middle-third losses per match',
    'xg_per_100': 'Open-play xG (proxy) per 100 episodes, each shot credited to the last episode before it',
    'opp_xg_after_loss_pm': f'Opponent open-play xG (proxy) within {LOSS_WINDOW_S:.0f} s of a middle-third loss, per '
                            'match',
    'entry_left_pct': '% of final-third entries crossing x = 66.7 in the left wing or left half-space',
    'entry_centre_pct': '% of final-third entries crossing x = 66.7 in the centre lane',
    'entry_right_pct': '% of final-third entries crossing x = 66.7 in the right wing or right half-space',
    'entry_wing_pct': '% of final-third entries through the two wing lanes',
    'entry_short_pct': '% of final-third entries made by a short pass (< ~32 m)',
    'entry_long_pct': '% of final-third entries made by a long pass (Opta long-ball / launch flag)',
    'entry_carry_pct': '% of final-third entries made by a carry (receiver or dribbler takes it over the line)',
    'prog_pass_pm': 'Progressive passes per match starting in the middle third',
    'prog_carry_pm': 'Progressive carries per match starting in the middle third',
}


def team_table(ep, D):
    """League context table: one row per team."""
    g = ep.groupby('team'); nm = g.match_id.nunique()
    pct = lambda m: m.groupby(ep.team).mean() * 100
    out = pd.DataFrame(
        {
            'episodes_pm': g.size() / nm, 'touches_pm': g.n_touch.sum() / nm, 'passes_per_episode': g.n_pass.mean(),
            'sec_per_episode': g.dur.mean(), 'back_pct': pct(ep.outcome == 'back to own third'),
            'entry_pct': pct(ep.entered), 'box_after_pct': pct(ep.box_after), 'lost_pct': pct(ep.lost),
            'xg_per_100': g.xg_after.mean() * 100, 'opp_xg_after_loss_pm': g.opp_xg_after.sum() / nm,
            'lost_pm': ep.lost.groupby(ep.team).sum() / nm,
        }
    )
    en = ep[ep.entered]
    ls = en.groupby(['team', 'entry_lane'], observed=True).size().unstack(fill_value=0)
    ls = ls.div(ls.sum(1), axis=0) * 100
    out['entry_left_pct'] = ls[['L half-space', 'L wing']].sum(1)
    out['entry_centre_pct'] = ls['Centre']
    out['entry_right_pct'] = ls[['R half-space', 'R wing']].sum(1)
    out['entry_wing_pct'] = ls[['L wing', 'R wing']].sum(1)
    mt = pd.crosstab(en.team, en.outcome, normalize='index') * 100
    for k in ('short pass', 'long pass', 'carry'):
        out[f'entry_{k.split()[0]}_pct'] = mt.get(k, 0)
    pa = progressive_actions(D)
    for k in ('pass', 'carry'):
        out[f'prog_{k}_pm'] = pa[pa.kind == k].groupby('team').size().reindex(out.index).fillna(0) / nm
    return out


def with_rank(tab, team):
    return bu.with_rank(tab, team, labels=METRIC_LABELS)


def outcome_mix(ep, by=None):
    if by is None: return (ep.outcome.value_counts(normalize=True) * 100).reindex(OUT_ORDER).fillna(0).round(1)
    g = ep.groupby(by, observed=True)
    m = g.outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUT_ORDER, fill_value=0) * 100
    return m.assign(n=g.size()).round(1)


def entry_lane_table(ep, team):
    """Entry lanes: team share vs league share (% of final-third entries), and the team's entry method mix per lane."""
    en = ep[ep.entered]; me = en[en.team == team]
    out = pd.DataFrame({'team_pct': me.entry_lane.value_counts(normalize=True) * 100,
                        'league_pct': en.entry_lane.value_counts(normalize=True) * 100}).reindex(gc.LANES)
    out['diff_pts'] = out.team_pct - out.league_pct
    mix = pd.crosstab(me.entry_lane, me.outcome, normalize='index') * 100
    return out.join(mix.reindex(columns=ENTRY_ORDER, fill_value=0)).round(1)


# ------------------------------------------------------------------ players / roles (Q5)
def _main_role(D, team):
    seg = D['segments']; seg = seg[seg.team == team]
    return seg.groupby(['player', 'role']).sec.sum().reset_index().sort_values('sec').groupby('player').role.last()


def progressors(D, ep, team, min_minutes=270):
    """Per player: minutes, share of the team's middle-third touches, progressive passes / carries from the middle
    third, final-third entries (passer or carrier); totals and per 90. Players under min_minutes are dropped."""
    t = D['touches']; mt = t[t.own & (t.team == team) & (t.phase == 'progression')]
    pa = progressive_actions(D); pa = pa[pa.team == team]
    en = ep[(ep.team == team) & ep.entered]
    seg = D['segments']
    out = pd.DataFrame({'minutes': seg[seg.team == team].groupby('player').sec.sum() / 60})
    out['mid_touch_pct'] = mt.playerName.value_counts(normalize=True) * 100
    out['prog_pass'] = pa[pa.kind == 'pass'].playerName.value_counts()
    out['prog_carry'] = pa[pa.kind == 'carry'].playerName.value_counts()
    out['entries'] = en.entry_player.value_counts()
    out = out.fillna(0)
    for k in ('prog_pass', 'prog_carry', 'entries'): out[f'{k}_p90'] = out[k] / out.minutes * 90
    out['prog_p90'] = out.prog_pass_p90 + out.prog_carry_p90
    out['role'] = _main_role(D, team)
    out.index.name = 'player'
    out = out[out.minutes >= min_minutes].sort_values('prog_p90', ascending=False)
    return out[['role', 'minutes', 'mid_touch_pct', 'prog_pass', 'prog_carry', 'entries', 'prog_pass_p90',
                'prog_carry_p90', 'entries_p90', 'prog_p90']].round(1)


def role_progression(D, team):
    """By positional role (at the time of the action): progressive actions from the middle third, share of the team's,
    split pass / carry, and the main players ('Name (n), ...') - feeds the report podium."""
    pa = progressive_actions(D); pa = pa[(pa.team == team) & pa.role.notna()]
    g = pa.groupby('role')
    out = pd.DataFrame({'actions': g.size(), 'passes': (pa.kind == 'pass').groupby(pa.role).sum(),
                        'carries': (pa.kind == 'carry').groupby(pa.role).sum()})
    out['share_pct'] = out.actions / len(pa) * 100
    out['main_players'] = g.playerName.agg(
        lambda v: ', '.join(f'{p} ({n})' for p, n in v.value_counts().head(2).items()))
    return out.sort_values('actions', ascending=False).round(1)


# ------------------------------------------------------------------ plotly figures
def _layout(fig, title, height=420, **kw):
    fig.update_layout(title=title, plot_bgcolor=C['surface'], paper_bgcolor=C['surface'], font=dict(color=C['ink']),
                      height=height, **kw)
    return fig


def _hover(x, D, team, extra=()):
    lab = gc.match_labels(D['matches'], team).reindex(x.match_id).values
    out = []
    for m, c, r in zip(lab, x.clock, x.itertuples()):
        if r.entered: who = f'{r.entry_player}' + (f' → {r.receiver}' if isinstance(r.receiver, str) else '')
        else: who = f'{r.last_player} ({r.last_type})'
        out.append(f'{m} · {c}<br>{who}<br>{r.outcome}, {int(r.n_pass)} pass{"" if r.n_pass == 1 else "es"} '
                   'in middle third')
    for col, fmt in extra: out = [h + '<br>' + fmt.format(v) for h, v in zip(out, x[col])]
    return out


def fig_progression_touches(D, team):
    """Interactive zone map: share of the team's middle-third (progression-phase) touches per zone x lane."""
    from fmptool.common import plotting as gp
    t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'progression')]
    lane_sh = pd.Series(gc.lane(o.y)).value_counts(normalize=True) * 100
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: where middle-third touches happen (share of {len(o)} touches)'),
        lanes=True, lane_labels={ln: f'<b>{lane_sh.get(ln, 0):.0f}%</b>' for ln in gc.LANES})
    return gp.add_zone_heatmap(fig, o.x, o.y, np.linspace(gc.THIRD1, gc.THIRD2, 4),
                               np.array(gc.LANE_EDGES[:-1] + [100.0]))


def _league_scatter(tab, team, x, y, xlab, ylab, title, xfmt='.1f', yfmt='.1f', logos=None, height=560):
    """One point per team, the team highlighted; dashed lines = league averages. logos: {team (data name): image
    path} (e.g. gr.team_logos(...)) - teams with a logo are drawn as their logo (the team larger, on a blue ring),
    teams without one as labelled dots. Logo size is a share of each axis span, so they stay square on screen."""
    import plotly.graph_objects as go
    from fmptool.common import display as gd
    logos = logos or {}
    is_t = np.asarray(tab.index == team); has_logo = np.array([t in logos for t in tab.index])
    names = np.array([gc.display_name(i) for i in tab.index])
    hov = f'%{{text}}<br>{xlab}: %{{x:{xfmt}}}<br>{ylab}: %{{y:{yfmt}}}<extra></extra>'
    # fixed axis ranges with padding, so logo sizes (data units) are known
    pad = lambda s: (s.min() - (s.max() - s.min()) * .08, s.max() + (s.max() - s.min()) * .08)
    xr, yr = pad(tab[x]), pad(tab[y]); xs, ys = xr[1] - xr[0], yr[1] - yr[0]
    fig = go.Figure()
    for sel, col, size, tc in ((~is_t & ~has_logo, C['grey'], 10, C['ink2']), (is_t & ~has_logo, C['blue'], 15, C['ink'])):
        fig.add_scatter(x=tab[x][sel], y=tab[y][sel], mode='markers+text', text=names[sel], textposition='top center',
                        textfont=dict(size=11, color=tc), showlegend=False,
                        marker=dict(size=size, color=col, line=dict(color=C['surface'], width=2)), hovertemplate=hov)
    if has_logo.any():
        if (is_t & has_logo).any():                     # blue ring behind the team's logo
            fig.add_scatter(x=tab[x][is_t], y=tab[y][is_t], mode='markers', showlegend=False, hoverinfo='skip',
                            marker=dict(size=72, color='rgba(42,120,214,.10)', line=dict(color=C['blue'], width=2)))
        imgs = []
        for t, xv, yv in zip(tab.index[has_logo], tab[x][has_logo], tab[y][has_logo]):
            f = .058 if t == team else .04                # share of the x span (~55 / ~38 px on a ~950 px wide plot)
            imgs.append(dict(source=gd._img_uri(logos[t]), xref='x', yref='y', x=xv, y=yv, sizex=f * xs,
                             sizey=f * ys * 2.2, xanchor='center', yanchor='middle', layer='above'))
        fig.update_layout(images=imgs)
        fig.add_scatter(x=tab[x][has_logo], y=tab[y][has_logo], mode='markers', text=names[has_logo],
                        marker=dict(size=30, color='rgba(0,0,0,0)'), showlegend=False, hovertemplate=hov)
    fig.add_shape(type='line', x0=tab[x].mean(), x1=tab[x].mean(), y0=0, y1=1, yref='paper', layer='below',
                  line=dict(color=C['grid'], dash='dash'))
    fig.add_shape(type='line', y0=tab[y].mean(), y1=tab[y].mean(), x0=0, x1=1, xref='paper', layer='below',
                  line=dict(color=C['grid'], dash='dash'))
    return _layout(fig, title, height=height, xaxis=dict(title=xlab, gridcolor=C['grid'], range=list(xr)),
                   yaxis=dict(title=ylab, gridcolor=C['grid'], range=list(yr)))


def fig_volume_vs_patience(ep, D, team, logos=None):
    """League scatter: middle-third episodes per match vs passes per episode. logos as in _league_scatter."""
    return _league_scatter(team_table(ep, D), team, 'episodes_pm', 'passes_per_episode',
                           'Middle-third episodes per match', 'Passes per episode in the middle third',
                           gc.titled('Middle-third volume vs patience (one point per team)')
                           + '<br><sup>dashed lines = league averages · hover a team for its values</sup>', logos=logos)


def fig_outcomes_by_state(ep, team):
    """Plotly: progression episode outcome mix by game state (stacked 100% bars)."""
    import plotly.graph_objects as go
    m = outcome_mix(ep[ep.team == team], 'state').reindex(['losing', 'drawing', 'winning'])
    fig = go.Figure()
    for k in OUT_ORDER:
        fig.add_bar(y=[f'{i} (n={int(n)})' for i, n in zip(m.index, m.n)], x=m[k], name=k, orientation='h',
                    marker=dict(color=OUT_COL[k], line=dict(color=C['surface'], width=2)),
                    hovertemplate=k + ': %{x:.1f}%<extra></extra>')
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: how middle-third episodes end, by game state (% of '
                                  'episodes)'),
                   height=380, barmode='stack', xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.2, traceorder='normal'))


def fig_outcomes_league(ep, team, exclude=('back to own third',)):
    """Plotly: outcome mix of middle-third episodes for every team, sorted by final-third entry rate. Episodes whose
    outcome is in `exclude` are left out and the shares are recomputed on the rest (bars still sum to 100%)."""
    import plotly.graph_objects as go
    ex = list(exclude or ())
    m = outcome_mix(ep[~ep.outcome.isin(ex)], 'team')
    m = m.assign(_e=m[ENTRY_ORDER].sum(1)).sort_values('_e')
    lab = [f'<b>{gc.display_name(i)}</b>' if i == team else gc.display_name(i) for i in m.index]
    fig = go.Figure()
    for k in [k for k in OUT_ORDER if k not in ex]:
        fig.add_bar(y=lab, x=m[k], name=k, orientation='h',
                    marker=dict(color=OUT_COL[k], line=dict(color=C['surface'], width=1)),
                    hovertemplate='%{y}<br>' + k + ': %{x:.1f}%<extra></extra>')
    sub = (f'<br><sup>episodes going {" / ".join(ex)} left out; shares are of the remaining episodes, so they are '
           'higher than the % of all episodes in the findings</sup>' if ex else '')
    return _layout(fig, gc.titled('How middle-third episodes end, every team (% of episodes, sorted by final-third '
                                  'entries)') + sub, height=660, barmode='stack',
                   xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.08, traceorder='normal'))


def loss_sequences(ep, D, team):
    """Sequences from each middle-third loss to the opponent's shot(s), same format and rules as bu.loss_sequences.
    Only open-play opponent shots are used (as in opp_shot_after), so a replay always matches a yellow / red dot.
    Note: the window is bu.LOSS_WINDOW_S (same 15 s as LOSS_WINDOW_S here)."""
    sh = D['shots']
    return bu.loss_sequences(ep.assign(exit_player=ep.last_player), dict(D, shots=sh[~sh.sp & ~sh.q_penalty]), team)


def fig_losses_map(ep, D, team):
    """Interactive middle-third losses at the team's last action (failed pass: its end point). Yellow = opponent
    open-play shot within LOSS_WINDOW_S, red = goal, grey ring = no shot. Clicking a yellow / red dot replays the
    sequence from the loss to the shot (same click script as bu.fig_losses_map: passes = arrows, carries = dotted
    lines, shot = star; clear with '✕ clear', a second click, double-click or Esc). In Jupyter show it with
    gp.show(fig); the report attaches the script itself."""
    from fmptool.common import plotting as gp
    x = ep[(ep.team == team) & ep.lost]; d = x.opp_shot_after > 0; gl = x.opp_goal_after > 0
    seqs = loss_sequences(ep, D, team)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: middle-third losses (n={len(x)}; {int(d.sum())} followed by an '
                        f'opponent open-play shot within {LOSS_WINDOW_S:.0f} s, {int(gl.sum())} by a goal)')
        + '<br><sup>dot = where the team last had the ball (failed pass: its end point)</sup>')
    s = x[~d]
    gp.add_points(fig, s.loss_x, s.loss_y, C['grey'], 'lost, no shot', _hover(s, D, team), size=7, filled=False)
    extra = (('opp_xg_after', 'opponent xG {:.2f}'),)
    for msk, col, name in ((d & ~gl, C['yellow'], 'opponent shot, no goal (size = xG)'),
                           (gl, C['red'], 'opponent goal (size = xG)')):
        s = x[msk]
        hv = [h + '<br><i>click to show the sequence</i>' for h in _hover(s, D, team, extra)]
        gp.add_points(fig, s.loss_x, s.loss_y, col, name, hv, size=(10 + 40 * s.opp_xg_after).tolist())
        fig.data[-1].customdata = [str(i) for i in s.index]
    fig.update_layout(meta=dict(gm_js=['loss_sequences'], seqs=seqs,
                                colors=dict(team=C['blue'], opp=C['ink'], shot=C['yellow'], goal=C['red'])))
    return fig


def fig_entry_map(ep, D, team, max_per_type=None, seed=0):
    """Interactive final-third entries (from -> to), coloured by method. Lane labels: team share of entries crossing
    x = 66.7 in that lane, and the league share."""
    from fmptool.common import plotting as gp
    x = ep[(ep.team == team) & ep.entered]
    lt = entry_lane_table(ep, team); n_l = x.entry_lane.value_counts()
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: entries into the final third by method and lane (n={len(x)})')
        + '<br><sup>lane label = team share (count) and league share · hover an end point for match and clock</sup>',
        lanes=True,
        lane_labels={ln: f'<b>{lt.loc[ln, "team_pct"]:.0f}%</b> ({n_l.get(ln, 0)})<br>league '
                         f'{lt.loc[ln, "league_pct"]:.0f}%' for ln in gc.LANES})
    fig.add_shape(type='line', x0=gc.THIRD2, x1=gc.THIRD2, y0=0, y1=100, layer='below',
                  line=dict(color=C['blue'], width=1.5, dash='dot'))
    for k, col in ENTRY_COL.items():
        s = x[x.outcome == k]; pct = (x.outcome == k).mean() * 100
        if max_per_type and len(s) > max_per_type: s = s.sample(max_per_type, random_state=seed)
        gp.add_segments(fig, s.from_x, s.from_y, s.to_x, s.to_y, col, f'{k} {pct:.0f}%', _hover(s, D, team))
    return fig


def fig_prog_pass_vs_carry(ep, D, team, logos=None):
    """League scatter: progressive passes vs carries per match from the middle third. logos as in _league_scatter."""
    return _league_scatter(team_table(ep, D), team, 'prog_pass_pm', 'prog_carry_pm', 'Progressive passes per match',
                           'Progressive carries per match',
                           gc.titled('Moving the ball forward from the middle third: passes vs carries (one point per '
                                     'team)') + '<br><sup>dashed lines = league averages · hover a team for its '
                                                'values</sup>', logos=logos)


def fig_progressors(D, ep, team, min_minutes=270, top=14):
    """Plotly: progressive passes, carries and final-third entries per 90 (players with >= min_minutes)."""
    import plotly.graph_objects as go
    p = progressors(D, ep, team, min_minutes).head(top).iloc[::-1]
    lab = [f'{n} ({ROLE_ABBR.get(r, r)})' for n, r in zip(p.index, p.role)]
    fig = go.Figure()
    for col, name, c in (('prog_pass_p90', 'progressive passes', C['blue']),
                         ('prog_carry_p90', 'progressive carries', C['aqua'])):
        fig.add_bar(y=lab, x=p[col], name=name, orientation='h',
                    marker=dict(color=c, line=dict(color=C['surface'], width=1)),
                    customdata=np.c_[p.minutes, p[col.replace('_p90', '')]],
                    hovertemplate='%{y}<br>' + name + ': %{x:.2f} per 90 (%{customdata[1]:.0f} in '
                                  '%{customdata[0]:.0f} min)<extra></extra>')
    fig.add_scatter(y=lab, x=p.entries_p90, mode='markers', name='final-third entries',
                    marker=dict(symbol='diamond', size=10, color=C['orange'], line=dict(color=C['surface'], width=1)),
                    customdata=p.entries, hovertemplate='%{y}<br>final-third entries: %{x:.2f} per 90 '
                                                        '(%{customdata:.0f})<extra></extra>')
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: who moves the ball forward from the middle third (per 90, '
                                  f'≥ {min_minutes} min)') + '<br><sup>bars = progressive passes and carries starting '
                   'in the middle third · diamond = final-third entries (passer or carrier)</sup>',
                   height=140 + 34 * len(p), barmode='stack', xaxis=dict(title='per 90 minutes', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.1))


# ------------------------------------------------------------------ profile map (league percentiles)
PROFILE_X = ('Patience', [('passes_per_episode', +1), ('sec_per_episode', +1), ('back_pct', +1),
                          ('entry_long_pct', -1)])
PROFILE_Y = ('Penetration', [('entry_pct', +1), ('box_after_pct', +1), ('xg_per_100', +1), ('lost_pct', -1)])
PROFILE_QUADRANTS = {'tr': 'Patient and penetrating', 'tl': 'Direct and penetrating', 'br': 'Patient, sterile',
                     'bl': 'Direct, ineffective'}
PROFILE_SHORT = {'passes_per_episode': 'passes per episode', 'sec_per_episode': 'seconds per episode',
                 'back_pct': '% back to own third', 'entry_long_pct': '% entries by long pass',
                 'entry_pct': '% entering final third', 'box_after_pct': '% reaching the box',
                 'xg_per_100': 'open-play xG per 100 episodes', 'lost_pct': '% lost'}


def profile_table(ep, D):
    """Patience and Penetration per team: composite score (mean z-score) and league percentile (0-100)."""
    from fmptool.common import display as gd
    tab = team_table(ep, D); out = {}
    for nm, spec in (PROFILE_X, PROFILE_Y):
        s, p, _ = gd.composite_scores(tab, spec); out[f'{nm.lower()}_score'] = s; out[f'{nm.lower()}_pct'] = p
    return pd.DataFrame(out).round(2).sort_values('penetration_pct', ascending=False)


def fig_progression_profile(ep, D, team, logos=None):
    """Interactive two-axis map: progression Patience (x) vs Penetration (y), league percentiles of composites."""
    from fmptool.common import display as gd
    return gd.fig_profile_map(team_table(ep, D), team, PROFILE_X, PROFILE_Y,
                              title=gc.titled('Patient vs penetrating progression'),
                              subtitle='League percentile of each composite index (50 = league midpoint) · hover a '
                                       'team for the metrics behind it',
                              quadrants=PROFILE_QUADRANTS, logos=logos, labels=PROFILE_SHORT)


# ------------------------------------------------------------------ middle-third passing network (reuses bu widget)
def progression_passes(D, team, include_transition=False):
    """Completed open-play passes that start AND end in the middle third; receiver = next own on-ball player."""
    t = D['touches']; o = t[t.own & (t.team == team)]
    nxt = o.groupby('seq_id')[['playerName', 'role']].shift(-1)
    p = o[(o.typeId == 1) & (o.outcome == 1)].assign(receiver=nxt.playerName, receiver_role=nxt.role)
    mid = lambda x: (x >= gc.THIRD1) & (x < gc.THIRD2)
    keep = ~p.set_piece & mid(p.x) & mid(p.q_end_x) & p.receiver.notna() & (p.playerName != p.receiver)
    if not include_transition: keep &= p.phase != 'att_transition'
    return p[keep]


def _mirror(role):
    """'left striker' <-> 'right striker' (and any other left/right pair); None for central roles."""
    if not isinstance(role, str): return None
    if role.startswith('left '): return 'right ' + role[5:]
    if role.startswith('right '): return 'left ' + role[6:]
    return None


def network_passes(D, team, xi_overrides=None, include_transition=False):
    """Middle-third passes for the network, with ONE fix to Opta's slot roles: a most-common-XI player listed in the
    mirror slot of his XI position (e.g. the XI right striker in the 'left striker' slot) is counted in his XI position.
    Opta's left/right slot often does not say where the strikers actually play (they swap from match to match), and
    position nodes labelled by their most frequent player then showed the same striker twice. Each node still sits at
    the average location of the passes made / received in it. Other roles are unchanged."""
    from fmptool.gamemodel import lineup as gl
    roles = bu.team_roles(D, team)
    xi = gl.common_xi(D, team, roles=[r for r in bu.ROLE_ORDER if r in roles], overrides=xi_overrides)
    xi_role = {p: r for p, r in zip(xi.player, xi.role) if isinstance(p, str)}
    p = progression_passes(D, team, include_transition).copy()
    for who, col in (('playerName', 'role'), ('receiver', 'receiver_role')):
        home = p[who].map(xi_role)
        swap = home.notna() & (p[col].map(_mirror) == home)
        p.loc[swap, col] = home[swap]
    return p[p.role.isin(roles) & p.receiver_role.isin(roles)], xi, roles


def network_data(D, team, xi_overrides=None, include_transition=False):
    """Same payload as bu.pass_network_data, built from the middle-third passes (see network_passes)."""
    p, xi, roles = network_passes(D, team, xi_overrides, include_transition)
    g = (p.groupby(['playerName', 'role', 'receiver', 'receiver_role'])
         .agg(n=('x', 'size'), sx0=('x', 'sum'), sy0=('y', 'sum'), sx1=('q_end_x', 'sum'), sy1=('q_end_y', 'sum'))
         .reset_index())
    seg = D['segments'][D['segments'].team == team]
    main_role = _main_role(D, team); mins = seg.groupby('player').sec.sum() / 60
    xi_names = [x for x in xi.player if isinstance(x, str)]
    xi_role = dict(zip(xi.player, xi.role)); order = {r: i for i, r in enumerate(bu.ROLE_ORDER)}
    players = []
    for nm in sorted(set(g.playerName) | set(g.receiver)):
        r = xi_role.get(nm, main_role.get(nm, ''))
        players.append(dict(name=nm, label=bu._surname(nm), role=r, abbr=ROLE_ABBR.get(r, r),
                            minutes=round(mins.get(nm, 0)), xi=nm in xi_role,
                            _o=(0 if nm in xi_role else 1, order.get(r, 99), -mins.get(nm, 0))))
    players.sort(key=lambda d: d.pop('_o'))
    dup = pd.Series([q['label'] for q in players]).duplicated(keep=False).values
    for pl, d in zip(players, dup):
        if d: pl['label'] = pl['name']
    rows = [[a, ra, b, rb, int(n), round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
            for a, ra, b, rb, n, x0, y0, x1, y1 in g.itertuples(index=False)]
    return dict(rows=rows, players=players, n_matches=int(p.match_id.nunique()), missing_xi=len(xi_names) < len(roles))


def progression_network_widget(D, team, xi_overrides=None, min_pair=5, min_involvements=10, include_transition=False,
                               height=640):
    """Interactive middle-third passing network by position with the player checklist (same widget and rules as
    bu.pass_network_widget; passes start AND end in the middle third)."""
    import json, uuid
    from fmptool.common import plotting as gp
    data = network_data(D, team, xi_overrides, include_transition)
    xr = [gc.THIRD1 - 6, gc.THIRD2 + 6]
    fig = gp.plotly_pitch(height=height)
    fig.update_layout(title=None, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(range=xr))
    title = gc.titled(f'{gc.display_name(team)}: passing network in the middle third')
    sub = (f'dot = average position of passes and receptions · size = involvements · arrow = passer → receiver '
           f'(≥{min_pair} passes that way; double arrow = both ways) · width = passes on the link · '
           f'{data["n_matches"]} matches · tick players to rebuild the network from the passes between them')
    data.update(fig=json.loads(fig.to_json()), minPair=min_pair, minInv=min_involvements, minShare=15, abbr=ROLE_ABBR,
                edgeRgb=','.join(map(str, bu.EDGE_RGB)), grey=C['grey'], ink=C['ink'], blue=C['blue'],
                xiTitle='Most common XI' + (' (analyst picks)' if xi_overrides else ''))
    uid = 'pn-' + uuid.uuid4().hex[:8]
    width = int(height * (xr[1] - xr[0]) * 1.05 / (106 * .68)) + 20
    frag = (bu._PN_CSS
            + f'<div class="pn-wrap" id="{uid}"><div class="pn-plot" style="height:{height}px;width:{width}px"></div>'
            f'<div class="pn-side"><div class="pn-list" style="max-height:{height - 30}px"></div>'
            '<div class="pn-status"></div></div></div>'
            + '<script>' + bu._PN_JS.replace('__ID__', uid).replace('__DATA__', json.dumps(data, ensure_ascii=False))
            .replace('</', '<\\/') + '</script>')
    return bu.PassNetworkWidget(frag, title, sub, height)


def pass_involvement(D, team, include_keeper=False, include_transition=False, min_minutes=270):
    """Players most involved in the middle-third passing (same passes as the network): passes made and received,
    totals and per 90 league minutes, sorted by total per 90 - same columns as bu.pass_involvement, so it feeds
    gr._player_podium. Players under `min_minutes` are left out, and so are keepers unless include_keeper."""
    p = progression_passes(D, team, include_transition)
    seg = D['segments'][D['segments'].team == team]
    tab = pd.DataFrame({'made': p.groupby('playerName').size(), 'received': p.groupby('receiver').size()})
    tab = tab.fillna(0).astype(int)
    tab['total'] = tab.made + tab.received
    tab['position'] = _main_role(D, team).reindex(tab.index)
    tab['minutes'] = (seg.groupby('player').sec.sum() / 60).reindex(tab.index).fillna(0).round().astype(int)
    for c in ('made', 'received', 'total'):
        tab[f'{c}_p90'] = tab[c] / tab.minutes.clip(lower=1) * 90
    tab = tab[tab.minutes >= min_minutes]
    if not include_keeper:
        tab = tab[tab.position != 'goalkeeper']
    tab.index.name = 'player'
    return tab.sort_values(['total_p90', 'total'], ascending=False)


WING_BACKS = ('left wing-back', 'right wing-back')


def wingback_receptions(D):
    """Every open-play pass received in the middle third by a wing-back (role at the time), all teams: did the
    receiver carry it (derived carry >= 5 m) and what did he do next. act = take-on / pass forward (> 5 m towards
    goal) / pass sideways / pass back (> 5 m away from goal) / pass failed / other. Teams without wing-backs have no
    rows, so league averages are over the wing-backs of the teams that use them."""
    t, c = D['touches'], D['carries']
    o = t[t.own & ~t.set_piece]
    prev = o.groupby('seq_id')[['typeId', 'outcome', 'playerName', 'q_end_x']].shift(1)
    mid = lambda v: (v >= gc.THIRD1) & (v < gc.THIRD2)
    rec = ((prev.typeId == 1) & (prev.outcome == 1) & (prev.playerName != o.playerName) & ~o.transition
           & mid(prev.q_end_x) & o.role.isin(WING_BACKS))
    r = o[rec].copy()
    r['carried'] = r.index.isin(c.index)
    ok = (r.typeId == 1) & (r.outcome == 1); dx = (r.q_end_x - r.x) * gc.PITCH_X / 100
    r['act'] = np.select([r.typeId == 3, ok & (dx > 5), ok & (dx < -5), ok, r.typeId == 1],
                         ['take-on', 'pass forward', 'pass back', 'pass sideways', 'pass failed'], 'other')
    r['side'] = np.where(r.role == 'left wing-back', 'left', 'right')
    return r[['team', 'match_id', 'playerName', 'role', 'side', 'carried', 'act']]


# ------------------------------------------------------------------ report chapter
QUESTIONS_PROGRESSION = {        # keys are internal ids only; display order: league, Q6, Q1, Q2, Q3, Q4, Q5
    'Q6': 'Passing Network',     # right after the league context, as in build-up
    'Q1': 'Circulation and Patience',
    'Q2': 'Reaching the Final Third',
    'Q3': 'Progression Turnovers',
    'Q4': 'Last Third Entries',
    'Q5': 'Progressors',
}
SECTION_ORDER = ('Q6', 'Q1', 'Q2', 'Q3', 'Q4', 'Q5')

PROGRESSION_METHOD = """
**Glossary**
- **Progression episode**: consecutive own-team actions in the middle third (33.3 <= x < 66.7) within one possession
  sequence. Set-piece sequences (corners, penalties, final-third free kicks, throw-ins into the box) and the first 10 s
  after an open-play regain are excluded.
- **Outcome** (what happens right after the last middle-third action): final-third entry by short pass, long pass,
  carry (the receiver or dribbler takes it over x = 66.7) or second ball kept; back to the own third; shot; lost; kept
  (stoppage).
- **Entry lane**: where the entry action crosses x = 66.7 (right wing / right half-space / centre / left half-space /
  left wing, split at y = 21.1, 36.8, 63.2, 78.9).
- **Progressive action**: completed pass or carry starting in the middle third that ends >= 25% and >= 5 m closer to
  goal. Carries are inferred from the gap between consecutive events (>= 5 m, <= 10 s).
- **Open-play xG per 100 episodes**: xG proxy (logistic model on league shots, no freeze frames) of open-play shots;
  set-piece shots and penalties excluded; each shot is credited to the last middle-third episode before it in the same
  sequence, so nothing is counted twice.
- **Loss danger**: opponent open-play shot within 15 s of a middle-third loss; loss location = the team's last action
  (failed pass: its end point).
- **Wing-back receptions**: open-play passes received in the middle third by a player in a wing-back position; carry =
  he then takes the ball >= 5 m himself, forward pass = his next pass goes > 5 m towards goal. League averages are over
  the wing-backs of the teams that use them.
- **Seconds per episode** run from the first to the last logged action, so a one-touch episode counts 0 s (Opta logs
  no receptions).
- **Passing network**: completed open-play passes that start and end in the middle third, drawn with the same rules
  as the build-up network. One exception: Opta's left / right slot often swaps the two strikers between matches
  without saying where they actually play, so a most-common-XI player listed in the mirror slot of his XI position
  (e.g. left vs right striker) is counted in his XI position; the dot still sits where his passes and receptions were.

**Limits**
- The middle third is a fixed pitch zone. Without tracking data we cannot see where the opponent's lines are, so these
  metrics do not tell us whether a pass broke a line or how high the opponent defended: a middle-third episode against
  a low block is not the same as one against a mid block.
- Event data has no pressure, body orientation or off-ball movement: we see where the ball went, not the options that
  were available.
"""


def progression_findings(ep, D, team):
    """Auto-generated, number-backed statements per section (no interpretation beyond what the numbers say)."""
    from fmptool.gamemodel import report as gr
    R, P = gr._rank, gr._pct
    x = ep[ep.team == team]; tt = team_table(ep, D); name = gc.display_name(team); T = tt.loc[team]; F = {}
    pt = profile_table(ep, D); px, py = pt.loc[team, 'patience_pct'], pt.loc[team, 'penetration_pct']
    quad = PROFILE_QUADRANTS[('t' if py >= 50 else 'b') + ('r' if px >= 50 else 'l')]
    F['league'] = [
        f'{name} have {len(x)} progression episodes in {x.match_id.nunique()} matches ({T.episodes_pm:.1f} per match, '
        f'{R(tt.episodes_pm, team)}).',
        f'{P(T.entry_pct)} of episodes enter the final third with control ({R(tt.entry_pct, team)}); {P(T.lost_pct)} '
        f'are lost ({R(tt.lost_pct, team)}).',
        f'Open-play xG per 100 episodes: {T.xg_per_100:.2f} ({R(tt.xg_per_100, team)}; league average '
        f'{tt.xg_per_100.mean():.2f}).',
        f'Profile map: Patience at the {gr._ord(int(round(px)))} league percentile, Penetration at the '
        f'{gr._ord(int(round(py)))} - '
        f'"{quad.lower()}" side of the map.',
    ]
    # Q6 passing network (middle third, XI positions as in the widget)
    nw, _, _ = network_passes(D, team)
    ab = lambda r: ROLE_ABBR.get(r, r)
    links = nw.groupby(['playerName', 'receiver']).size().nlargest(3)
    made = nw.groupby('role').size() / len(nw) * 100; got = nw.groupby('receiver_role').size() / len(nw) * 100
    inv = pass_involvement(D, team).head(3)
    F['Q6'] = [
        f'{len(nw)} completed open-play passes inside the middle third between the 11 most played positions '
        f'({len(nw) / nw.match_id.nunique():.0f} per match).',
        'Most frequent links: ' + ', '.join(f'{bu._surname(a)} → {bu._surname(b)} {n}' for (a, b), n in links.items())
        + '.',
        'Positions making the most of these passes: ' + ', '.join(f'{ab(r)} {v:.0f}%' for r, v in made.nlargest(3).items())
        + '; receiving the most: ' + ', '.join(f'{ab(r)} {v:.0f}%' for r, v in got.nlargest(3).items()) + '.',
        'Most involved per 90 (≥ 270 min, keeper excluded): '
        + ', '.join(f'{p} {r.total_p90:.1f}' for p, r in inv.iterrows()) + '.',
    ]
    # Q1 circulation and patience
    st = outcome_mix(x, 'state')
    back = lambda s: st.loc[s, 'back to own third'] if s in st.index else np.nan
    ent = lambda s: st.loc[s, ENTRY_ORDER].sum() if s in st.index else np.nan
    sk = (x.start_kind.value_counts(normalize=True) * 100).head(3)
    F['Q1'] = [
        f'{T.touches_pm:.0f} own touches per match in middle-third episodes ({R(tt.touches_pm, team)}); '
        f'{T.passes_per_episode:.1f} passes per episode ({R(tt.passes_per_episode, team)}).',
        f'{P(T.back_pct)} of episodes go back to the own third ({R(tt.back_pct, team)}).',
        f'By game state, back to own third: losing {P(back("losing"))}, drawing {P(back("drawing"))}, winning '
        f'{P(back("winning"))}; final-third entries {P(ent("losing"))} / {P(ent("drawing"))} / {P(ent("winning"))}.',
        'Episodes start: ' + ', '.join(f'{k} {P(v)}' for k, v in sk.items()) + '.',
    ]
    # Q2 reaching the final third
    F['Q2'] = [
        f'{P(T.entry_pct)} enter the final third ({R(tt.entry_pct, team)}), and the sequence reaches the box after '
        f'{P(T.box_after_pct)} of episodes ({R(tt.box_after_pct, team)}).',
        f'{P(T.lost_pct)} of episodes end with the ball lost ({R(tt.lost_pct, team)}).',
        f'{int(x.shot_after.sum())} episodes lead to an open-play shot ({x.xg_after.sum():.1f} xG, '
        f'{int(x.goal_after.sum())} goals) - {T.xg_per_100:.2f} xG per 100 episodes ({R(tt.xg_per_100, team)}).',
    ]
    # Q3 progression turnovers
    lt = x[x.lost]
    F['Q3'] = [
        f'{T.lost_pm:.1f} middle-third losses per match ({R(tt.lost_pm, team, "most", "fewest")}).',
        f'{int((lt.opp_shot_after > 0).sum())} of {len(lt)} losses are followed by an opponent open-play shot within '
        f'{LOSS_WINDOW_S:.0f} s ({T.opp_xg_after_loss_pm:.2f} xG per match, {R(tt.opp_xg_after_loss_pm, team)}), '
        f'{int((lt.opp_goal_after > 0).sum())} by a goal.',
        'Lost most often by: ' + ', '.join(f'{p} ({n})' for p, n in lt.last_player.value_counts().head(3).items()) + '.',
    ]
    # Q4 last third entries (channels + methods)
    lane = entry_lane_table(ep, team)
    F['Q4'] = [
        f'Entries by side: left {P(T.entry_left_pct)}, centre {P(T.entry_centre_pct)}, right '
        f'{P(T.entry_right_pct)} (league averages {P(tt.entry_left_pct.mean())} / {P(tt.entry_centre_pct.mean())} / '
        f'{P(tt.entry_right_pct.mean())}).',
        'By lane (team vs league): ' + ', '.join(f'{ln} {P(r.team_pct)} vs {P(r.league_pct)}'
                                                 for ln, r in lane.iterrows()) + '.',
        f'Entry method: short pass {P(T.entry_short_pct)} ({R(tt.entry_short_pct, team)}), long pass '
        f'{P(T.entry_long_pct)} ({R(tt.entry_long_pct, team)}), carry {P(T.entry_carry_pct)} '
        f'({R(tt.entry_carry_pct, team)}).',
        f'{T.prog_pass_pm:.1f} progressive passes per match from the middle third ({R(tt.prog_pass_pm, team)}) and '
        f'{T.prog_carry_pm:.1f} progressive carries ({R(tt.prog_carry_pm, team)}).',
    ]
    # Q5 progressors
    rp = role_progression(D, team).head(3); pg = progressors(D, ep, team).head(3)
    F['Q5'] = [
        'Progressive actions from the middle third by position: '
        + ', '.join(f'{ro} {P(r.share_pct)} ({r.main_players})' for ro, r in rp.iterrows()) + '.',
        'Highest per 90 (≥ 270 min): ' + ', '.join(f'{p} {r.prog_p90:.1f} ({int(r.prog_pass)} passes, '
                                                    f'{int(r.prog_carry)} carries)' for p, r in pg.iterrows()) + '.',
    ]
    return F


# ------------------------------------------------------------------ note templates (see report: NoteValue)
def progression_note_context(ep, D, team, xi_overrides=None):
    """Every field available to the progression note templates. Same syntax as the build-up notes:
    {entry_pct:.0f} value, {entry_pct.rank} '3rd highest of 20', {lost_pm.fewest} '2nd fewest of 20',
    {entry_pct.avg:.0f} league average, {link[1]} 1st item of a ranked list, {state[winning].back:.0f} group item.
    List them with print(gr.note_fields(pg.progression_note_context(ep_prog, D, TEAM)))."""
    from fmptool.gamemodel import report as gr
    NV, G, ns = gr.NoteValue, gr._Group, gr._ns
    tt = team_table(ep, D); x = ep[ep.team == team]; ab = lambda r: ROLE_ABBR.get(r, r); ctx = {}
    for c in tt.columns:                                         # every league-context metric, with rank / avg
        ctx[c] = NV(tt.at[team, c], tt[c], team)
    # passing network: passes per match between the 11 most played positions, every team (league average / rank)
    per = {}
    for tm in tt.index:
        p, _, _ = network_passes(D, tm, xi_overrides if tm == team else None)
        per[tm] = len(p) / max(ep[ep.team == tm].match_id.nunique(), 1)
    per = pd.Series(per); ctx['pn_passes_pm'] = NV(per[team], per, team)
    nw, _, _ = network_passes(D, team, xi_overrides)
    occ = pd.concat([nw[['role', 'playerName']].set_axis(['role', 'p'], axis=1),
                     nw[['receiver_role', 'receiver']].set_axis(['role', 'p'], axis=1)])
    main = occ.groupby('role').p.agg(lambda v: v.value_counts().index[0])      # most frequent player per position
    lab = lambda r: f'{ab(r)} ({bu._surname(main.get(r, ""))})'
    links = nw.groupby(['role', 'receiver_role']).size().sort_values(ascending=False).head(5)
    ctx['link'] = G({i + 1: f'{lab(a)} → {lab(b)} {n}' for i, ((a, b), n) in enumerate(links.items())})
    inv = pass_involvement(D, team)
    ctx['involved'] = G({i + 1: f'{p} ({r.made_p90:.1f}, {r.received_p90:.1f}, {r.total_p90:.1f})'
                         for i, (p, r) in enumerate(inv.head(5).iterrows())})
    # touches and entries by lane (team shares; group keys = lane names)
    t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'progression')]
    tl = pd.Series(gc.lane(o.y)).value_counts(normalize=True) * 100
    ctx['touch_lane'] = G({ln: NV(tl.get(ln, 0)) for ln in gc.LANES})
    el = entry_lane_table(ep, team)
    ctx['entry_lane'] = G({ln: NV(el.at[ln, 'team_pct']) for ln in gc.LANES})
    ctx['entry_lane_avg'] = G({ln: NV(el.at[ln, 'league_pct']) for ln in gc.LANES})
    # game state: back to own third / final-third entries / lost, % of episodes
    st = outcome_mix(x, 'state').reindex(['losing', 'drawing', 'winning']).fillna(0)
    ctx['state'] = G({s: ns(n=int(r.n), back=NV(r['back to own third']), entry=NV(r[ENTRY_ORDER].sum()),
                            lost=NV(r['lost'])) for s, r in st.iterrows()})
    # final-third outcomes and losses
    sh = int(x.shot_after.sum())
    ctx['shot_eps'] = ns(n=sh, pct=NV(sh / max(len(x), 1) * 100), xg=NV(x.xg_after.sum()),
                         goals=int(x.goal_after.sum()))
    lx = x[x.lost]; ls = int((lx.opp_shot_after > 0).sum())
    ctx['loss'] = ns(n=len(lx), shot=ls, shot_pct=NV(ls / max(len(lx), 1) * 100), xg=NV(lx.opp_xg_after.sum()),
                     goals=int((lx.opp_goal_after > 0).sum()))
    ctx['losers'] = ', '.join(f'{p} ({n})' for p, n in lx.last_player.value_counts().head(3).items())
    # wing-backs after receiving in the middle third: carry / forward-pass share, team vs league (teams with WBs)
    wb = wingback_receptions(D); mine = wb[wb.team == team]
    ctx['wb'] = G()
    for side in ('left', 'right'):
        me, lg = mine[mine.side == side], wb[wb.side == side]
        ctx['wb'][side] = ns(n=len(me), carry=NV(me.carried.mean() * 100), fwd=NV((me.act == 'pass forward').mean() * 100),
                             carry_avg=NV(lg.carried.mean() * 100), fwd_avg=NV((lg.act == 'pass forward').mean() * 100))
    # progressors: by position and by player
    rp = role_progression(D, team)
    ctx['prog_role'] = G({i + 1: f'{ab(r)} {row.share_pct:.0f}% ({row.main_players})'
                          for i, (r, row) in enumerate(rp.head(5).iterrows())})
    pr = progressors(D, ep, team)
    ctx['progressor'] = G({i + 1: f'{p} ({int(r.prog_pass)} passes, {int(r.prog_carry)} carries)'
                           for i, (p, r) in enumerate(pr.head(5).iterrows())})
    ctx['progressor_p90'] = G({i + 1: f'{p} {r.prog_p90:.1f} per 90 ({int(r.prog_pass)} passes, '
                                      f'{int(r.prog_carry)} carries)' for i, (p, r) in enumerate(pr.head(5).iterrows())})
    return ctx


def progression_chapter(ep, D, team, notes=None, xi_overrides=None):
    """Progression chapter for report.write_report: league context, then QUESTIONS_PROGRESSION in SECTION_ORDER.
    notes: {'assessment': free text, 'league'|'Q1'..'Q6': markdown, may contain {placeholders} - see
    progression_note_context}; a non-empty section note replaces that section's auto-generated findings."""
    from fmptool.gamemodel import report as gr
    if notes:
        notes = gr.fill_notes(notes, progression_note_context(ep, D, team, xi_overrides))
    notes = notes or {}; ctx = gr._Ctx(); F = progression_findings(ep, D, team)
    x = ep[ep.team == team]; name = gc.display_name(team); Q = QUESTIONS_PROGRESSION; tt = team_table(ep, D)
    logos = gr.team_logos(ep.team.unique())
    # build in page order: the first plotly figure built is the one that loads plotly.js
    sec = [('league', 'League context',
            gr._summary(F['league'], notes.get('league'))
            + gr._plotly(fig_progression_profile(ep, D, team, logos=logos), ctx)
            + gr._details('All progression metrics: value, league average, rank (1 = highest value)',
                          gr._table(with_rank(tt, team))))]
    body = {}
    body['Q6'] = (gr._widget(progression_network_widget(D, team, xi_overrides=xi_overrides), ctx)
                  + gr._player_podium(pass_involvement(D, team), name,
                                      'Most involved in the middle-third passing (keeper excluded): passes made and '
                                      'received per 90 minutes (season total in brackets), ordered by made + received '
                                      'per 90; players with at least 270 league minutes'))
    body['Q1'] = (gr._plotly(fig_volume_vs_patience(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_progression_touches(D, team), ctx)
                  + gr._plotly(fig_outcomes_by_state(ep, team), ctx)
                  + gr._details('Outcome mix by how the episode started (% of episodes)',
                                gr._table(outcome_mix(x, 'start_kind').sort_values('n', ascending=False))))
    body['Q2'] = gr._plotly(fig_outcomes_league(ep, team), ctx)
    body['Q3'] = gr._plotly(fig_losses_map(ep, D, team), ctx)
    pairs = (x[x.entered & x.receiver.notna()].groupby(['entry_player', 'receiver']).size()
             .sort_values(ascending=False).head(12).rename('entries').to_frame())
    q4 = ['entry_short_pct', 'entry_long_pct', 'entry_carry_pct', 'prog_pass_pm', 'prog_carry_pm']
    body['Q4'] = (gr._plotly(fig_entry_map(ep, D, team), ctx)
                  + '<div class="row">'
                  + gr._table(entry_lane_table(ep, team).drop(columns='diff_pts'),
                              'Entry lanes: team vs league share, and method mix per lane (%)')
                  + gr._table(pairs, 'Most frequent entry pairs (passer → receiver)', digits=0) + '</div>'
                  + gr._plotly(fig_prog_pass_vs_carry(ep, D, team, logos=logos), ctx)
                  + gr._table(with_rank(tt[q4], team), 'Entry methods and progressive actions vs the league'))
    rp = role_progression(D, team)                      # podium: positions with >= 2% of the progressive actions
    body['Q5'] = (gr._podium(rp[rp.share_pct >= 2], name,
                             "Who progresses from the middle third: position at the time, % of the team's progressive "
                             'passes and carries (count); photo = main player in that position',
                             stat_col='share_pct', n_col='actions', note_col='main_players', exclude=())
                  + gr._plotly(fig_progressors(D, ep, team), ctx)
                  + gr._details('Players: middle-third involvement and progression (≥ 270 min)',
                                gr._table(progressors(D, ep, team))))
    sec += [(k, Q[k], gr._summary(F[k], notes.get(k)) + body[k]) for k in SECTION_ORDER]
    return dict(id='progression', title='Progression', sections=sec, ctx=ctx, intro=PROGRESSION_METHOD,
                assessment=notes.get('assessment'))
