"""Phase 1 - build-up (own third). Metrics for any TEAM, league context, plots (mplsoccer / plotly)."""
from __future__ import annotations
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc

PRESS_ZONE_X = 60.0        # presser-frame x >= 60, i.e. the ball is in the building team's first 40% of the pitch
PRESS_PRE_S, PRESS_POST_S = 3.0, 2.0
LOSS_WINDOW_S = 15.0       # opponent shot within this many seconds of an own-third loss
SECOND_BALL_S = 8.0
ACTION_NAMES = {
    1: 'pass',
    2: 'offside pass',
    3: 'take-on',
    7: 'tackle',
    8: 'interception',
    10: 'save/block',
    11: 'claim',
    12: 'clearance',
    13: 'shot',
    14: 'shot',
    15: 'shot',
    16: 'goal',
    41: 'punch',
    42: 'skill',
    49: 'recovery',
    50: 'dispossessed',
    51: 'error',
    52: 'keeper pick-up',
    54: 'smother',
    59: 'sweeper',
    61: 'ball touch',
    74: 'blocked pass',
}
ACTIVE_WINS = {
    'tackle',
    'interception',
    'recovery',
    'blocked pass',
    'clearance',
    'save/block',
    'claim',
    'keeper pick-up',
    'smother',
    'sweeper',
    'punch',
}
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100', red='#e34948', grey='#898781',
         ink='#0b0b0b', ink2='#52514e', grid='#e1e0d9', surface='#fcfcfb')
EXIT_COL = {'short pass': C['blue'], 'long pass': C['orange'], 'carry': C['aqua'], 'second ball': C['yellow']}
OUT_ORDER = ['short pass', 'carry', 'long pass', 'second ball', 'kept (stoppage)', 'lost long', 'lost short']
OUT_COL = dict(zip(OUT_ORDER, [C['blue'], C['aqua'], C['orange'], C['yellow'], '#c3c2b7', '#e87ba4', C['red']]))

# ------------------------------------------------------------------ episodes
def buildup_episodes(D, include_transition=False):
    """One row per build-up episode = consecutive own-team touches in the own third inside one sequence
    (set-piece sequences excluded; first 10 s after an open-play regain excluded unless include_transition).
    Computed for every team so the same table gives league context."""
    t, s, e, sh = D['touches'], D['seqs'], D['e'], D['shots']
    o = t[t.own & ~t.set_piece].copy()
    o['bu'] = (o.x < gc.THIRD1) & (include_transition | ~o.transition)
    g = o.groupby('seq_id')
    o['ep_start'] = o.bu & ~g.bu.shift(1, fill_value=False)
    o['ep_id'] = np.where(o.bu, o.ep_start.cumsum(), -1)
    o['is_first'] = g.cumcount() == 0
    o['prev_trans'] = g.transition.shift(1, fill_value=False)
    reach = np.where((o.typeId == 1) & (o.outcome == 1), np.maximum(o.x, o.q_end_x.fillna(0)), o.x)
    o['fut_max_x'] = pd.Series(reach, index=o.index)[::-1].groupby(o.seq_id[::-1]).cummax()[::-1]
    nx = o.groupby('seq_id')[['x', 'y', 'playerId', 'playerName', 'fut_max_x']].shift(-1).add_prefix('n_')
    o = o.join(nx)
    b = o[o.bu]
    gb = b.groupby('ep_id')
    F = gb.head(1).set_index('ep_id')
    L_raw = gb.tail(1)
    L = L_raw.set_index('ep_id')  # true first/last rows
    ep = pd.DataFrame(
        {
            'seq_id': F.seq_id,
            'poss_id': F.poss_id,
            'match_id': F.match_id,
            'mcode': F.mcode,
            'grp': F.grp,
            'team': F.team,
            'opp': F.opp,
            'is_home': F.is_home,
            'gd': F.gd,
            'men_diff': F.men_diff,
            'minute': F.minute,
            'clock': F.clock,
            'periodId': F.periodId,
            't_start': F.tsec,
            't_last': L.tsec,
            'x_start': F.x,
            'y_start': F.y,
            'n_touch': gb.size(),
            'n_pass': (b.typeId == 1).groupby(b.ep_id).sum(),
            'gk_involved': gb.is_gk.any(),
            'last_player': L.playerName,
        }
    )
    ep['state'] = gc.state_label(ep.gd)
    seq_start = s.start_type.reindex(F.seq_id).values
    ep['start_kind'] = np.where(F.is_first, seq_start, np.where(F.prev_trans, 'after_regain', 'recycled'))
    has_next = L.n_x.notna()
    lpass = L.typeId == 1
    lok = lpass & (L.outcome == 1)
    longb = lpass & (L.q_long_ball | L.q_launch)
    end_type = s.end_type.reindex(F.seq_id).values
    diff = L.playerId != L.n_playerId
    end_in = L.q_end_x < gc.THIRD1                                   # pass was received inside the own third ...
    cdist = gc.dist_m(L.q_end_x, L.q_end_y, L.n_x, L.n_y)
    recv_carry = (
        has_next & lok & diff & end_in & (cdist >= gc.CARRY_MIN_M)
    )  # ... and the receiver carried it out (no reception event in Opta)
    ep['outcome'] = np.select(
        [recv_carry, has_next & lok & diff & longb, has_next & lok & diff, has_next & ~diff,
         has_next, np.isin(end_type, ['turnover', 'stop_lost']) & longb, np.isin(end_type, ['turnover', 'stop_lost'])],
        ['carry', 'long pass', 'short pass', 'carry', 'second ball', 'lost long', 'lost short'], 'kept (stoppage)')
    ep['progressed'] = has_next.values
    ep['lost'] = ep.outcome.isin(['lost long', 'lost short'])
    ep['went_long'] = longb.values  # last own-third action was a long ball, whatever happened next
    isp = ep.outcome.isin(['long pass', 'short pass'])
    ep['exit_player'] = np.where(recv_carry, L.n_playerName, L.playerName)   # passer, or the carrier
    ep['receiver'] = np.where(isp, L.n_playerName, None)
    # geometry of the exit action: from -> to
    ep['from_x'] = np.where(recv_carry, L.q_end_x, L.x); ep['from_y'] = np.where(recv_carry, L.q_end_y, L.y)
    ep['exit_x'] = np.where(isp, L.q_end_x, L.n_x); ep['exit_y'] = np.where(isp, L.q_end_y, L.n_y)
    w = (
        ((gc.THIRD1 - ep.from_x) / (ep.exit_x - ep.from_x).replace(0, np.nan)).clip(0, 1).fillna(1)
    )  # where the action crosses the line
    ep['cross_y'] = ep.from_y + w * (ep.exit_y - ep.from_y)
    ep['exit_lane'] = pd.Series(gc.lane(ep.cross_y.fillna(50)), index=ep.index).where(ep.progressed)
    # Inter's own record of the loss (failed pass: its end point; other actions: where they happened). Replaced below by
    # the opponent's regain spot whenever the first opponent on the ball is found.
    ep['action_loss_x'] = np.where(lpass & ~lok, L.q_end_x, L.x)
    ep['action_loss_y'] = np.where(lpass & ~lok, L.q_end_y, L.y)
    ep['reached_final_third'] = ep.progressed & (L.n_fut_max_x >= gc.THIRD2)
    # pressure proxy: opponent attempted tackles (type 83), challenges (45) and fouls in the building team's first 40%,
    # from PRESS_PRE_S before the first touch to PRESS_POST_S after the last one. Tackles won / interceptions are
    # deliberately left out: they ARE the loss, so they would make "pressed -> lost" true by construction.
    d = e[(e.typeId.isin([83, 45]) | ((e.typeId == 4) & (e.outcome == 0))) & (e.x >= PRESS_ZONE_X)]
    ep['press_events'] = gc.sum_in_windows(
        d.mcode * 2 + d.is_home, d.tsec, ep.mcode * 2 + ~ep.is_home, ep.t_start - PRESS_PRE_S, ep.t_last + PRESS_POST_S
    )
    ep['pressed'] = ep.press_events > 0
    # what the possession produced / what a loss cost
    px = sh.join(t[['poss_id']], how='left').groupby('poss_id').xg.agg(['sum', 'size'])
    ep['poss_xg'] = px['sum'].reindex(ep.poss_id).fillna(0).values
    ep['poss_shot'] = px['size'].reindex(ep.poss_id).fillna(0).values > 0
    k = sh.mcode * 2 + sh.is_home; qk = ep.mcode * 2 + ~ep.is_home
    ep['opp_shot_after'] = gc.sum_in_windows(k, sh.tsec, qk, ep.t_last, ep.t_last + LOSS_WINDOW_S) * ep.lost
    ep['opp_xg_after'] = gc.sum_in_windows(k, sh.tsec, qk, ep.t_last, ep.t_last + LOSS_WINDOW_S, sh.xg) * ep.lost
    ep['opp_goal_after'] = gc.sum_in_windows(k, sh.tsec, qk, ep.t_last, ep.t_last + LOSS_WINDOW_S, sh.goal) * ep.lost
    r = s[(s.start_type == 'regain')]
    ep['second_ball_won'] = (
        gc.sum_in_windows(r.grp * 2 + r.is_home, r.t0, ep.grp * 2 + ep.is_home, ep.t_last, ep.t_last + SECOND_BALL_S)
        > 0
    ) & (ep.outcome == 'lost long')
    # how the ball was lost and who won it: the losing action, and the first opponent on-ball event after it (same half)
    ep['last_type'] = L.typeId.map(ACTION_NAMES).fillna('other').values
    ep.loc[(L.typeId == 1).values & (L.q_long_ball | L.q_launch).values, 'last_type'] = 'long pass'
    opp = t                                                                    # every on-ball event, both teams
    K = 1e7; key = opp.grp.values * 2 + opp.is_home.values
    order = np.argsort(key * K + opp.index.values); A = (key * K + opp.index.values)[order]
    q = (ep.grp.values * 2 + (~ep.is_home.values)) * K + L_raw.index.values
    j = np.searchsorted(A, q, side='right'); j = np.clip(j, 0, len(A) - 1)
    hit = (A[j] // K) == (ep.grp.values * 2 + (~ep.is_home.values))
    won = opp.iloc[order[j]]
    ep['won_by'] = np.where(hit & ep.lost.values, won.playerName.fillna('?').values, None)
    ep['won_how'] = np.where(hit & ep.lost.values, won.typeId.map(ACTION_NAMES).fillna('other').values, None)
    # loss location = where the first opponent on the ball made his action, mirrored into the building team's frame
    # (each team's events are stored attacking left -> right, so the opponent's (x, y) becomes (100 - x, 100 - y))
    use = hit & ep.lost.values
    ep['loss_x'] = np.where(use, 100 - won.x.values, ep.action_loss_x)
    ep['loss_y'] = np.where(use, 100 - won.y.values, ep.action_loss_y)
    return ep

# ------------------------------------------------------------------ metric tables
def goal_kick_table(D):
    """Per team: goal kicks, share short (ends in own third), share long (Opta long-ball flag), long completion."""
    e = D['e']; g = e[(e.typeId == 1) & e.q_goal_kick]
    out = pd.DataFrame(
        {
            'n': g.groupby('team').size(),
            'short_pct': (g.q_end_x < gc.THIRD1).groupby(g.team).mean() * 100,
            'long_pct': g.groupby('team').q_long_ball.mean() * 100,
            'mean_len_m': g.groupby('team').q_length.mean(),
        }
    )
    return out.join(g[g.q_long_ball].groupby('team').outcome.mean().mul(100).rename('long_completed_pct'))

def goal_kick_lanes(D, team):
    """Goal kicks by landing lane (same 5-lane model as the exit maps): count, share, completion, and how many end in
    the own third."""
    e = D['e']; g = e[(e.team == team) & (e.typeId == 1) & e.q_goal_kick].copy()
    g['lane'] = gc.lane(g.q_end_y)
    out = pd.DataFrame(
        {
            'n': g.groupby('lane', observed=False).size(),
            'share_pct': g.groupby('lane', observed=False).size() / len(g) * 100,
            'completed_pct': g.groupby('lane', observed=False).outcome.mean() * 100,
            'end_own_third_pct': (g.q_end_x < gc.THIRD1).groupby(g.lane, observed=False).mean() * 100,
        }
    ).reindex(gc.LANES)
    out.loc['total'] = [len(g), 100.0, g.outcome.mean() * 100, (g.q_end_x < gc.THIRD1).mean() * 100]
    out.index.name = 'landing lane'
    return out.round(1)

def goal_kick_targets(D, team, merged=True):
    """Who goal kicks go to, by positional role at that moment (formation slot -> role, see core.add_roles). Receiver
    = next own-team player on the ball in the same sequence (completed kicks only); share = % of ALL goal kicks, so the
    'not completed' row makes the column sum to ~100. merged=True: one display column 'pct% (n)'; False: numeric
    columns."""
    t = D['touches']; o = t[t.own]
    nxt = o.groupby('seq_id')[['role', 'playerName']].shift(-1)
    g = o[(o.team == team) & (o.typeId == 1) & o.q_goal_kick].join(nxt, rsuffix='_rec')
    ok = (g.outcome == 1) & g.role_rec.notna()
    rec = g[ok]
    tab = rec.groupby('role_rec').agg(goal_kicks=('x', 'size'))
    tab['share_pct'] = tab.goal_kicks / len(g) * 100
    tab['main_receivers'] = rec.groupby('role_rec').playerName_rec.agg(
        lambda v: ', '.join(f'{p} ({n})' for p, n in v.value_counts().head(3).items())
    )
    tab = tab.sort_values('goal_kicks', ascending=False)
    miss = len(g) - ok.sum()
    tab.loc['not completed'] = [miss, miss / len(g) * 100, '']
    tab.index.name = 'receiver role'; tab['goal_kicks'] = tab.goal_kicks.astype(int)
    tab['share_pct'] = (
        tab.share_pct.astype(float).round(0).astype(int)
    )  # whole percentages (may not sum to exactly 100)
    if merged:                                                                  # display form: '19% (13)'
        tab.insert(0, 'goal_kicks_pct', [f'{p}% ({n})' for p, n in zip(tab.share_pct, tab.goal_kicks)])
        tab = tab.drop(columns=['goal_kicks', 'share_pct'])
    return tab

def team_table(ep, D):
    """League context table: one row per team."""
    n = ep.groupby('team').size(); nm = ep.groupby('team').match_id.nunique(); g = ep.groupby('team')
    out = pd.DataFrame({'episodes_pm': n / nm, 'progress_pct': g.progressed.mean() * 100,
                        'short_exit_pct': ep.outcome.isin(['short pass', 'carry']).groupby(ep.team).mean() * 100,
                        'went_long_pct': g.went_long.mean() * 100,
                        'lost_short_pct': (ep.outcome == 'lost short').groupby(ep.team).mean() * 100,
                        'lost_short_pm': (ep.outcome == 'lost short').groupby(ep.team).sum() / nm,
                        'opp_xg_after_loss_pm': g.opp_xg_after.sum() / nm,
                        'reach_final_third_pct': g.reached_final_third.mean() * 100,
                        'passes_per_episode': g.n_pass.mean(), 'pressed_pct': g.pressed.mean() * 100})
    pr = ep[ep.progressed]
    ls = pr.groupby(['team', 'exit_lane'], observed=True).size().unstack(fill_value=0)
    ls = ls.div(ls.sum(1), axis=0) * 100
    out['exit_left_pct'] = ls[['L half-space', 'L wing']].sum(1)
    out['exit_right_pct'] = ls[['R half-space', 'R wing']].sum(1)
    out['exit_centre_pct'] = ls['Centre']
    return out.join(goal_kick_table(D)[['short_pct', 'long_pct']].add_prefix('gk_'))

METRIC_LABELS = {
    # team_table
    'episodes_pm': 'Build-up episodes per match (open-play possession in own third; set pieces and first 10 s after a '
                   'regain excluded)',
    'progress_pct': '% of episodes where the ball leaves the own third with control (short pass, long pass, carry or '
                    'second ball kept)',
    'short_exit_pct': '% of episodes that exit the own third by a short pass or a carry',
    'went_long_pct': '% of episodes whose last own-third action is a long ball (Opta long-ball / launch flag), '
                     'completed or not',
    'lost_short_pct': '% of episodes lost in short play (last action not a long ball)',
    'lost_short_pm': 'Short build-up losses per match',
    'opp_xg_after_loss_pm': 'Opponent xG (proxy) within 15 s of a build-up loss, per match',
    'reach_final_third_pct': '% of episodes whose sequence later reaches the final third with a controlled action',
    'passes_per_episode': 'Average passes per episode inside the own third',
    'pressed_pct': '% of episodes with an opponent attempted tackle / challenge / foul in the first 40% (events-only '
                   'pressure proxy)',
    'exit_left_pct': '% of controlled exits crossing the third line in the left wing or left half-space',
    'exit_right_pct': '% of controlled exits crossing the third line in the right wing or right half-space',
    'exit_centre_pct': '% of controlled exits crossing the third line in the centre lane',
    'gk_short_pct': '% of goal kicks whose end point is inside the own third',
    'gk_long_pct': '% of goal kicks flagged as long balls by Opta',
    # goal_kick_table
    'n': 'Goal kicks taken (season)',
    'short_pct': '% of goal kicks whose end point is inside the own third',
    'long_pct': '% of goal kicks flagged as long balls by Opta',
    'mean_len_m': 'Average goal-kick length (m)',
    'long_completed_pct': '% of long goal kicks completed to a teammate',
    # losses tables (notebook Q5)
    'per_match': 'Losses of this type per match',
    'opp_shots_15s': 'Opponent shots within 15 s of the loss (season)',
    'opp_xg_15s': 'Opponent xG (proxy) within 15 s of the loss (season)',
    'opp_goals_15s': 'Opponent goals within 15 s of the loss (season)',
    # sensitivity / extra
    'carry_exit_pct': '% of episodes that exit the own third by a carry',
}

def with_rank(tab, team, labels=None):
    """Metric description, TEAM value, league mean and rank (1 = highest value) for every column."""
    labels = {**METRIC_LABELS, **(labels or {})}
    r = tab.rank(ascending=False, method='min')
    out = pd.DataFrame(
        {
            'metric': [labels.get(c, c) for c in tab.columns],
            'team': tab.loc[team],
            'league_avg': tab.mean(),
            'rank_of_20': r.loc[team].astype(int),
        },
        index=tab.columns,
    )
    xg = [c for c in tab.columns if 'xg' in c.lower()]  # xG values are small: 2 decimals, everything else 1
    out[['team', 'league_avg']] = out[['team', 'league_avg']].astype(float).round(1)
    if xg:
        out.loc[xg, ['team', 'league_avg']] = (
            pd.DataFrame({'team': tab.loc[team, xg], 'league_avg': tab[xg].mean()}).round(2).values
        )
    out.index.name = 'column'
    return out

def outcome_mix(ep, by=None):
    if by is None: return (ep.outcome.value_counts(normalize=True) * 100).reindex(OUT_ORDER).fillna(0).round(1)
    g = ep.groupby(by, observed=True)
    m = g.outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUT_ORDER, fill_value=0) * 100
    return m.assign(n=g.size()).round(1)

def player_roles(D, team):
    """Who carries the build-up: share of build-up passes, receptions, progressive passes / carries."""
    t, c = D['touches'], D['carries']
    o = t[t.own & (t.team == team)]
    nxt = o.groupby('seq_id')[['playerName']].shift(-1)
    p = o[(o.phase == 'build_up') & (o.typeId == 1)].assign(receiver=nxt.playerName)
    p['prog'] = gc.is_progressive(p.x, p.y, p.q_end_x, p.q_end_y) & (p.outcome == 1)
    g = p.groupby('playerName')
    tab = pd.DataFrame(
        {
            'passes': g.size(),
            'pass_share_pct': g.size() / len(p) * 100,
            'completion_pct': g.outcome.mean() * 100,
            'long_pct': g.q_long_ball.mean() * 100,
            'prog_passes': g.prog.sum(),
            'avg_y': g.y.mean(),
        }
    )
    rec = p[p.outcome == 1].groupby('receiver').size().rename('receptions')
    cc = (
        c[(c.team == team) & (c.phase == 'build_up')]
        .groupby('playerName')
        .agg(carries=('dist', 'size'), prog_carries=('progressive', 'sum'))
    )
    pos = D['lineups'].merge(D['e'][['playerId', 'playerName']].drop_duplicates(), on='playerId')
    pos = pos[pos.pos != 'SUB'].groupby('playerName').pos.agg(lambda v: v.mode().iat[0])
    return (
        tab.join(rec)
        .join(cc)
        .join(pos)
        .fillna({'receptions': 0, 'carries': 0, 'prog_carries': 0})
        .sort_values('passes', ascending=False)
        .round(1)
    )

def press_response(ep, D, team):
    """(a) episode level: pressed vs not; (b) match level: long share vs opponent press index
    (opponent's season PPDA in its matches against everyone else)."""
    x = ep[ep.team == team]
    a = pd.DataFrame(
        {
            'n': x.groupby('pressed').size(),
            'went_long_pct': x.groupby('pressed').went_long.mean() * 100,
            'progressed_pct': x.groupby('pressed').progressed.mean() * 100,
            'lost_short_pct': (x.outcome == 'lost short').groupby(x.pressed).mean() * 100,
            'passes': x.groupby('pressed').n_pass.mean(),
        }
    ).round(1)
    pp = gc.ppda_table(D['e']); tm = pp[pp.team == team].match_id
    oth = pp[~pp.match_id.isin(tm)].groupby('team')[['opp_passes', 'def_actions']].sum()
    oth['opp_ppda_season'] = oth.opp_passes / oth.def_actions
    e = D['e']; own = e[(e.team == team) & (e.typeId == 1) & (e.x < gc.THIRD1) & ~e.q_corner & ~e.q_throw_in]
    m = pd.DataFrame(
        {
            'own_third_passes': own.groupby(['match_id', 'opp']).size(),
            'long_pct': own.groupby(['match_id', 'opp']).q_long_ball.mean() * 100,
        }
    ).reset_index()
    gk = own[own.q_goal_kick].groupby('match_id').q_long_ball.mean().mul(100).rename('gk_long_pct')
    z = ep[ep.team == team]
    me = pd.DataFrame(
        {
            'went_long_pct': z.groupby('match_id').went_long.mean() * 100,
            'lost_short': (z.outcome == 'lost short').groupby(z.match_id).sum(),
            'episodes': z.groupby('match_id').size(),
            'press_events': z.groupby('match_id').press_events.sum(),
        }
    )
    m = m.join(gk, on='match_id').join(me, on='match_id').join(oth.opp_ppda_season, on='opp')
    m['press_events_per_episode'] = m.press_events / m.episodes
    m['label'] = gc.match_labels(D['matches'], team).reindex(m.match_id).values
    rk = lambda v: pd.Series(np.asarray(v)).rank().values
    corr = {
        k: round(float(np.corrcoef(rk(m.opp_ppda_season), rk(m[k].fillna(m[k].mean())))[0, 1]), 2)
        for k in ('long_pct', 'gk_long_pct', 'went_long_pct', 'press_events_per_episode')
    }
    return a, m, corr

def examples(ep, D, team, mask, sort_by=None, n=5, cols=()):
    """Video list: match + period clock of the episode's first touch, one episode per match."""
    x = ep[(ep.team == team) & mask]
    if sort_by: x = x.sort_values(sort_by, ascending=False)
    x = x.groupby('match_id', sort=False).head(1).head(n)
    lab = gc.match_labels(D['matches'], team)
    return x.assign(match=lab.reindex(x.match_id).values)[
        ['match', 'clock', 'exit_player', 'receiver', 'outcome', *cols]
    ]

# ------------------------------------------------------------------ plots (run in Jupyter; need mplsoccer / plotly)
def _pitch(**kw):
    from mplsoccer import Pitch
    return Pitch(pitch_type='opta', pitch_color=C['surface'], line_color='#c3c2b7', linewidth=1, **kw)

def _draw(ax, figsize=(9, 6)):
    pitch = _pitch()
    if ax is None:
        fig, ax = pitch.draw(figsize=figsize)
    else:
        pitch.draw(ax=ax); fig = ax.figure
    return pitch, fig, ax

def _lane_labels_static(ax, lane_tab, fmt):
    """Lane guide lines + 'lane name / value' labels just inside the right touchline area (static mplsoccer plots)."""
    for i, ln in enumerate(gc.LANES):
        y0, y1 = gc.LANE_EDGES[i], min(gc.LANE_EDGES[i + 1], 100)
        if i < 4: ax.plot([0, 100], [y1, y1], color=C['grid'], lw=.8, zorder=1)
        ax.text(
            98.5,
            (y0 + y1) / 2,
            f'{ln}\n{fmt(lane_tab.loc[ln])}',
            ha='right',
            va='center',
            fontsize=9,
            color=C['ink2'],
            zorder=4,
            bbox=dict(boxstyle='round,pad=0.2', fc=C['surface'], ec='none', alpha=0.8),
        )

def plot_goal_kicks(D, team, ax=None):
    """Where goal kicks land. Blue dot = completed, orange ring = not completed. Right: share of goal kicks landing in
    each lane."""
    e = D['e']; g = e[(e.team == team) & (e.typeId == 1) & e.q_goal_kick]
    pitch, fig, ax = _draw(ax); ok = g.outcome == 1
    pitch.scatter(
        g.q_end_x[ok],
        g.q_end_y[ok],
        ax=ax,
        s=28,
        color=C['blue'],
        edgecolors=C['surface'],
        linewidth=0.8,
        label='completed',
        zorder=3,
    )
    pitch.scatter(
        g.q_end_x[~ok],
        g.q_end_y[~ok],
        ax=ax,
        s=28,
        facecolors='none',
        edgecolors=C['orange'],
        linewidth=1.2,
        label='not completed',
        zorder=3,
    )
    ax.plot([gc.THIRD1, gc.THIRD1], [0, 100], color=C['grey'], lw=.8, ls=(0, (4, 4)))
    _lane_labels_static(ax, goal_kick_lanes(D, team), lambda r: f"{r.share_pct:.0f}% ({int(r.n)})")
    ax.set_title(
        gc.titled(
            f'{gc.display_name(team)} goal kicks: {(g.q_end_x < gc.THIRD1).mean() * 100:.0f}% end in own third '
            f'(n={len(g)})'
        ),
        color=C['ink'],
        fontsize=11,
        loc='left',
    )
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 0), ncol=2, frameon=False, fontsize=8)
    return fig, ax

def plot_exit_map(ep, team, ax=None, max_lines=700, seed=0):
    """How the ball leaves the own third: the exit action (pass or carry) from start to end, colour = type.
    Lane shares (where the action crosses the third line) are printed on the right."""
    x = ep[(ep.team == team) & ep.progressed]
    pitch, fig, ax = _draw(ax, (10, 6.5))
    smp = x.sample(min(max_lines, len(x)), random_state=seed)
    for k, col in EXIT_COL.items():
        s = smp[smp.outcome == k]
        pitch.lines(s.from_x, s.from_y, s.exit_x, s.exit_y, ax=ax, color=col, lw=1, alpha=.3, zorder=2)
        pitch.scatter(
            s.exit_x,
            s.exit_y,
            ax=ax,
            s=9,
            color=col,
            alpha=0.75,
            zorder=3,
            label=f'{k} ({(x.outcome == k).mean() * 100:.0f}%)',
        )
    sh = x.exit_lane.value_counts(normalize=True) * 100
    for i, ln in enumerate(gc.LANES):
        y0, y1 = gc.LANE_EDGES[i], min(gc.LANE_EDGES[i + 1], 100)
        if i < 4: ax.plot([0, 100], [y1, y1], color=C['grid'], lw=.8, zorder=1)
        ax.text(
            98.5, (y0 + y1) / 2, f'{ln}\n{sh.get(ln, 0):.0f}%', ha='right', va='center', fontsize=9, color=C['ink2']
        )
    ax.plot([gc.THIRD1, gc.THIRD1], [0, 100], color=C['grey'], lw=.8, ls=(0, (4, 4)))
    ax.set_title(
        gc.titled(f'{gc.display_name(team)}: exits from the own third by type and lane (n={len(x)}, {len(smp)} drawn)'),
        color=C['ink'],
        fontsize=11,
        loc='left',
    )
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 0), ncol=4, frameon=False, fontsize=8)
    return fig, ax

def plot_buildup_touches(D, team, ax=None):
    """Share of build-up phase touches by zone (x-bands of 11.1 x the 5 lanes)."""
    t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'build_up')]
    pitch, fig, ax = _draw(ax)
    bs = pitch.bin_statistic(
        o.x,
        o.y,
        statistic='count',
        bins=(np.linspace(0, 100, 10), np.array(gc.LANE_EDGES[:-1] + [100.0])),
        normalize=True,
    )
    bs['statistic'] = np.where(bs['statistic'] == 0, np.nan, bs['statistic'])
    pitch.heatmap(bs, ax=ax, cmap='Blues', edgecolors=C['surface'], linewidth=1.5, vmin=0)
    pitch.label_heatmap(
        bs, ax=ax, str_format='{:.0%}', color=C['ink'], fontsize=8, ha='center', va='center', exclude_zeros=True
    )
    ax.set_title(
        gc.titled(f'{gc.display_name(team)}: where build-up touches happen (share of {len(o)} touches)'),
        color=C['ink'],
        fontsize=11,
        loc='left',
    )
    return fig, ax

def plot_own_third_losses(ep, team, ax=None):
    """Short build-up losses at the opponent's regain spot. Within 15 s: yellow = opponent shot, no goal; red = opponent
    goal (size = xG proxy); grey ring = no shot."""
    x = ep[(ep.team == team) & (ep.outcome == 'lost short')]
    pitch, fig, ax = _draw(ax); d = x.opp_shot_after > 0; gl = x.opp_goal_after > 0
    pitch.scatter(
        x.loss_x[~d],
        x.loss_y[~d],
        ax=ax,
        s=18,
        facecolors='none',
        edgecolors=C['grey'],
        linewidth=0.8,
        label='no shot within 15 s',
        zorder=2,
    )
    for m, col, lab in (
        (d & ~gl, C['yellow'], 'opponent shot, no goal (size = xG)'),
        (gl, C['red'], 'opponent goal (size = xG)'),
    ):
        pitch.scatter(
            x.loss_x[m],
            x.loss_y[m],
            ax=ax,
            s=40 + 600 * x.opp_xg_after[m],
            color=col,
            edgecolors=C['surface'],
            linewidth=0.8,
            alpha=0.9,
            label=lab,
            zorder=3,
        )
    ax.set_title(
        gc.titled(
            f'{gc.display_name(team)}: short build-up losses (n={len(x)}; {int(d.sum())} led to a shot, '
            f'{int(gl.sum())} to a goal, {x.opp_xg_after.sum():.1f} xG)'
        ),
        color=C['ink'],
        fontsize=11,
        loc='left',
    )
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False, fontsize=8)
    return fig, ax

def fig_outcomes_by_state(ep, team):
    """Plotly: build-up episode outcome mix by game state (stacked 100% bars, hover for values)."""
    import plotly.graph_objects as go
    m = outcome_mix(ep[ep.team == team], 'state').reindex(['losing', 'drawing', 'winning'])
    fig = go.Figure()
    for k in OUT_ORDER:
        fig.add_bar(
            y=[f'{i} (n={int(n)})' for i, n in zip(m.index, m.n)],
            x=m[k],
            name=k,
            orientation='h',
            marker=dict(color=OUT_COL[k], line=dict(color=C['surface'], width=2)),
            hovertemplate=k + ': %{x:.1f}%<extra></extra>',
        )
    fig.update_layout(
        barmode='stack',
        title=gc.titled(f'{gc.display_name(team)}: how build-up episodes end, by game state (% of episodes)'),
        plot_bgcolor=C['surface'],
        paper_bgcolor=C['surface'],
        font=dict(color=C['ink']),
        xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
        legend=dict(orientation='h', y=-0.2, traceorder='normal'),
        height=380,
    )
    return fig

def fig_long_vs_press(m, team, y='went_long_pct'):
    """Plotly: one dot per match - opponent's season PPDA (lower = presses more) vs share of build-up episodes ending in
    a long ball."""
    import plotly.graph_objects as go
    fig = go.Figure(
        go.Scatter(
            x=m.opp_ppda_season,
            y=m[y],
            mode='markers',
            marker=dict(size=10, color=C['blue'], line=dict(color=C['surface'], width=2)),
            text=m.label,
            hovertemplate='%{text}<br>opponent PPDA %{x:.1f}<br>long %{y:.1f}%<extra></extra>',
        )
    )
    fig.update_layout(
        title=gc.titled(
            f'{gc.display_name(team)}: long-ball share of build-up vs how hard the opponent presses (one dot per match)'
        ),
        plot_bgcolor=C['surface'],
        paper_bgcolor=C['surface'],
        font=dict(color=C['ink']),
        xaxis=dict(
            title='Opponent season PPDA vs other teams (axis reversed: right = presses more)',
            gridcolor=C['grid'],
            autorange='reversed',
        ),
        yaxis=dict(title='% of build-up episodes ending in a long ball', gridcolor=C['grid'], ticksuffix='%'),
        height=420,
    )
    return fig

# ------------------------------------------------------------------ interactive pitch plots (plotly, see plotting.py)
def _hover(x, D, team, extra=()):
    lab = gc.match_labels(D['matches'], team).reindex(x.match_id).values
    def who(r):
        if r.lost:                                   # passer (action) -> first opponent on the ball
            if not isinstance(r.won_by, str):got = ''
            elif r.won_how in ACTIVE_WINS:got = f' → won by {r.won_by} ({r.won_how})'
            else: got = f' → to {r.won_by}'           # loose ball / misplaced pass: the opponent simply played on
            return f'{r.exit_player} ({r.last_type}){got}'
        return f'{r.exit_player} → {r.receiver}' if isinstance(r.receiver, str) and r.receiver else f'{r.exit_player}'
    out = [
        f'{m} · {c}<br>{who(r)}<br>{r.outcome}, {int(r.n_pass)} pass{"" if int(r.n_pass) == 1 else "es"} in own third'
        for m, c, r in zip(lab, x.clock, x.itertuples())
    ]
    for col, fmt in extra: out = [h + '<br>' + fmt.format(v) for h, v in zip(out, x[col])]
    return out

def fig_exit_map(ep, D, team, max_per_type=None, seed=0):
    """Interactive exit map: every exit action from the own third (start -> end), coloured by type.
    Hover an end point for match + clock (video look-up); click legend entries to isolate a type; drag to zoom."""
    from fmptool.common import plotting as gp
    x = ep[(ep.team == team) & ep.progressed]
    sh = x.exit_lane.value_counts(normalize=True) * 100
    n_l = x.exit_lane.value_counts()  # lane shares of exits (where the action crosses the third line)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: exits from the own third by type and lane (n={len(x)})')
        + '<br><sup>hover an end point for match and clock</sup>',
        lanes=True,
        lane_labels={ln: f'<b>{sh.get(ln, 0):.0f}%</b> ({n_l.get(ln, 0)})' for ln in gc.LANES},
    )
    for k, col in EXIT_COL.items():
        s = x[x.outcome == k]; pct = (x.outcome == k).mean() * 100
        if max_per_type and len(s) > max_per_type: s = s.sample(max_per_type, random_state=seed)
        gp.add_segments(fig, s.from_x, s.from_y, s.exit_x, s.exit_y, col, f'{k} {pct:.0f}%', _hover(s, D, team))
    return fig

SHOT_TYPES = (13, 14, 15, 16)


def loss_sequences(ep, D, team):
    """For every build-up loss of `team` followed by an opponent shot within LOSS_WINDOW_S: every on-ball action from
    the losing action to the last opponent shot of the window, plus the derived carries in between, in the building team's frame
    (team attacking left -> right, so the opponent attacks towards x = 0). Returns {episode id (str): dict(title,
    actions)}; each action = dict(k=pass|carry|shot|other, side=team|opp, x0, y0, x1, y1, ok, txt)."""
    t, c, sh = D['touches'], D['carries'], D['shots']
    x = ep[(ep.team == team) & ep.lost & (ep.opp_shot_after > 0)]
    lab = gc.match_labels(D['matches'], team)
    out = {}
    for eid, r in x.iterrows():
        s = sh[(sh.match_id == r.match_id) & (sh.team == r.opp) & (sh.tsec > r.t_last)
               & (sh.tsec <= r.t_last + LOSS_WINDOW_S)].sort_values('tsec')
        if s.empty:
            continue
        last = s.iloc[-1]                                  # up to the LAST shot of the window (rebounds, the goal)
        w = t[(t.match_id == r.match_id) & (t.tsec >= r.t_last) & (t.tsec <= last.tsec + 0.5)].sort_index()
        w = w[w.index <= last.name]                          # file order = Opta's chronological order
        cw = c[(c.match_id == r.match_id) & (c.tsec >= r.t_last) & (c.tsec < last.tsec)]
        flip = lambda side, *v: [None if pd.isna(a) else round(float(100 - a if side == 'opp' else a), 1) for a in v]
        rows = []
        for ix, e in w.iterrows():
            side = 'team' if e.team == team else 'opp'
            if e.typeId in (1, 2):
                x0, y0, x1, y1 = flip(side, e.x, e.y, e.q_end_x, e.q_end_y)
                kind, ok = 'pass', bool(e.outcome == 1)
                txt = f'{e.playerName} pass' + ('' if ok else ' (not completed)')
            elif e.typeId in SHOT_TYPES:
                x0, y0 = flip(side, e.x, e.y); x1 = y1 = None; kind, ok = 'shot', True
                xg = sh.xg.get(ix, np.nan); gl = bool(sh.goal.get(ix, False))
                txt = f'{e.playerName} shot, xG {xg:.2f}' + (' - GOAL' if gl else '')
            else:
                x0, y0 = flip(side, e.x, e.y); x1 = y1 = None; kind, ok = 'other', bool(e.outcome == 1)
                txt = f'{e.playerName} {ACTION_NAMES.get(e.typeId, "action")}'
            rows.append((e.tsec, dict(k=kind, side=side, x0=x0, y0=y0, x1=x1, y1=y1, ok=ok, txt=f'{e.clock} {txt}')))
        acts = [a for _, a in rows]
        for i in range(len(acts) - 1):                      # Opta logs a save just BEFORE the shot it stops
            a0, a1 = acts[i], acts[i + 1]
            if a0['txt'].endswith('save/block') and a1['k'] == 'shot' and a0['txt'][:5] == a1['txt'][:5]:
                acts[i], acts[i + 1] = a1, a0
        # a carry goes right after the last event at or before its start (it runs from that action to the next one)
        for _, cr in cw.sort_values('tsec', ascending=False).iterrows():
            side = 'team' if cr.team == team else 'opp'
            x0, y0, x1, y1 = flip(side, cr.x, cr.y, cr.end_x, cr.end_y)
            pos = sum(1 for ts, _ in rows if ts <= cr.tsec + 1e-6)
            acts.insert(pos, dict(k='carry', side=side, x0=x0, y0=y0, x1=x1, y1=y1, ok=True,
                                  txt=f'{cr.clock} {cr.playerName} carry {cr.dist:.0f} m'))
        shots_txt = ', '.join(f'{p} xG {g:.2f}' + (' GOAL' if gl else '') for p, g, gl in zip(s.playerName, s.xg, s.goal))
        out[str(eid)] = dict(
            title=f'{lab.get(r.match_id, "")} · {w.iloc[0].clock} · lost by {r.exit_player} ({r.last_type}) -> '
                  f'{len(s)} shot{"s" if len(s) > 1 else ""} within {last.tsec - r.t_last:.0f} s: {shots_txt}',
            actions=acts,
        )
    return out


def fig_losses_map(ep, D, team):
    """Interactive build-up losses (short and long), plotted where the opponent first had the ball (regain spot).
    Within 15 s of the loss: yellow = opponent shot, no goal; red = opponent goal; grey ring = no shot.
    Clicking a yellow / red dot draws the sequence from the loss to the shot (passes = arrows, carries = dotted
    lines, shot = star); clear it with '✕ clear' under the pitch, by clicking the dot or the sequence again,
    double-clicking, or Esc. The hint / sequence line under the pitch is added by the click script. Show it with gp.show(fig) in Jupyter -
    the click needs the script that gp.show / the report add."""
    from fmptool.common import plotting as gp
    x = ep[(ep.team == team) & ep.lost]; d = x.opp_shot_after > 0; gl = x.opp_goal_after > 0
    seqs = loss_sequences(ep, D, team)
    fig = gp.plotly_pitch(
        title=gc.titled(
            f'{gc.display_name(team)}: build-up losses (n={len(x)}; {int(d.sum())} followed by an opponent shot '
            f'within {LOSS_WINDOW_S:.0f} s, {int(gl.sum())} by a goal)'
        )
        + '<br><sup>dot = where the opponent first had the ball</sup>'
    )
    for k, col in (('lost short', C['grey']), ('lost long', '#c3c2b7')):
        s = x[(x.outcome == k) & ~d]
        gp.add_points(fig, s.loss_x, s.loss_y, col, k + ', no shot', _hover(s, D, team), size=7, filled=False)
    extra = (('opp_xg_after', 'opponent xG {:.2f}'), ('opp_goal_after', 'goals {:.0f}'))
    for m, col, name in (
        (d & ~gl, C['yellow'], 'opponent shot, no goal (size = xG)'),
        (gl, C['red'], 'opponent goal (size = xG)'),
    ):
        s = x[m]
        hv = [h + '<br><i>click to show the sequence</i>' for h in _hover(s, D, team, extra)]
        gp.add_points(fig, s.loss_x, s.loss_y, col, name, hv, size=(10 + 40 * s.opp_xg_after).tolist())
        fig.data[-1].customdata = [str(i) for i in s.index]
    fig.update_layout(meta=dict(gm_js=['loss_sequences'], seqs=seqs, colors=dict(team=C['blue'], opp=C['ink'],
                                                                              shot=C['yellow'], goal=C['red'])))
    return fig

def fig_goal_kicks(D, team):
    """Interactive goal kicks: start -> landing point, completed vs not; lane labels = share of goal kicks landing in
    each lane; under the pitch = share ending in the own / middle / final third."""
    from fmptool.common import plotting as gp
    e = D['e']; g = e[(e.team == team) & (e.typeId == 1) & e.q_goal_kick]
    lab = gc.match_labels(D['matches'], team).reindex(g.match_id).values
    o = D['touches']; o = o[o.own]
    rec = o.groupby('seq_id').playerName.shift(-1).reindex(g.index)        # next own-team on-ball player = receiver
    rec = np.where(g.outcome == 1, rec.fillna('?'), 'not completed')
    hov = np.array(
        [
            f'{m} · {c}<br>taker: {p} → {r}<br>{l:.0f} m'
            for m, c, p, r, l in zip(lab, g.clock, g.playerName, rec, g.q_length)
        ]
    )
    lt = goal_kick_lanes(D, team)
    fig = gp.plotly_pitch(
        title=gc.titled(
            f'{gc.display_name(team)} goal kicks: {(g.q_end_x < gc.THIRD1).mean() * 100:.0f}% end in own third '
            f'(n={len(g)})'
        ),
        lanes=True,
        lane_labels={ln: f'<b>{lt.loc[ln, "share_pct"]:.0f}%</b> ({int(lt.loc[ln, "n"])})' for ln in gc.LANES},
    )
    # along the touchline: where goal kicks end by third, pct% (n)
    th = pd.cut(g.q_end_x, [-1, gc.THIRD1, gc.THIRD2, 101], labels=['Own third', 'Middle third', 'Final third'])
    for (lab, n), x0, x1 in zip(
        th.value_counts(sort=False).items(), (0, gc.THIRD1, gc.THIRD2), (gc.THIRD1, gc.THIRD2, 100)
    ):
        fig.add_annotation(x=(x0 + x1) / 2, y=-6, text=f'{lab}: <b>{n / len(g) * 100:.0f}%</b> ({n})', showarrow=False,
                           font=dict(size=12, color=C['ink2']), xanchor='center', yanchor='middle')
    fig.update_layout(yaxis=dict(range=[-10, 103]))
    for ok, name, col in ((True, 'completed', C['blue']), (False, 'not completed', C['orange'])):
        m = (g.outcome == 1).values == ok; s = g[m]
        gp.add_segments(fig, s.x, s.y, s.q_end_x, s.q_end_y, col, name, hov[m].tolist(), opacity=.25, marker_size=7)
    return fig

def fig_buildup_touches(D, team):
    """Interactive zone map: share of build-up touches per third-of-third x lane (true lane widths)."""
    from fmptool.common import plotting as gp
    t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'build_up')]
    lane_sh = pd.Series(gc.lane(o.y)).value_counts(normalize=True) * 100  # total share per lane (sums the row of cells)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: where build-up touches happen (share of {len(o)} touches)'),
        lanes=True,
        lane_labels={ln: f'<b>{lane_sh.get(ln, 0):.0f}%</b>' for ln in gc.LANES},
    )
    return gp.add_zone_heatmap(fig, o.x, o.y, np.linspace(0, gc.THIRD1, 4), np.array(gc.LANE_EDGES[:-1] + [100.0]))

# ------------------------------------------------------------------ league-context infographic spec
# kind: 'higher_better' / 'lower_better' = effectiveness; 'style' = a choice, neither end better;
# 'context' = mostly driven by the opponent / game situation.
LEAGUE_CONTEXT_SPEC = [
    dict(
        col='progress_pct',
        label='Gets out of the own third with control',
        kind='higher_better',
        fmt='{:.0f}%',
        note='% of episodes ending with a controlled action beyond the own third',
    ),
    dict(
        col='reach_final_third_pct',
        label='Build-up leads to the final third',
        kind='higher_better',
        fmt='{:.0f}%',
        note='% of episodes whose sequence later reaches the final third',
    ),
    dict(
        col='lost_short_pct',
        label='Short-play losses',
        kind='lower_better',
        fmt='{:.1f}%',
        note='% of episodes lost in short play; fewer is better',
    ),
    dict(
        col='lost_short_pm',
        label='Short-play losses per match',
        kind='lower_better',
        fmt='{:.1f}',
        note='fewer is better',
    ),
    dict(
        col='opp_xg_after_loss_pm',
        label='Danger conceded after losses',
        kind='lower_better',
        fmt='{:.2f}',
        note='opponent xG within 15 s of a build-up loss, per match; less is better',
    ),
    dict(
        col='passes_per_episode',
        label='Patience in build-up',
        kind='style',
        fmt='{:.1f}',
        left='quick / direct',
        right='many passes',
        note='passes per episode inside the own third',
    ),
    dict(
        col='short_exit_pct',
        label='Exits short (pass or carry)',
        kind='style',
        fmt='{:.0f}%',
        left='rarely',
        right='mostly short',
    ),
    dict(
        col='went_long_pct',
        label='Episodes ending in a long ball',
        kind='style',
        fmt='{:.0f}%',
        left='rarely long',
        right='often long',
    ),
    dict(
        col='gk_short_pct',
        label='Goal kicks played short',
        kind='style',
        fmt='{:.0f}%',
        left='kicks long',
        right='plays short',
        note='% of goal kicks ending inside the own third',
    ),
    dict(
        col='exit_left_pct',
        label='Exits via the left',
        kind='style',
        fmt='{:.0f}%',
        left='less left',
        right='more left',
    ),
    dict(
        col='exit_centre_pct',
        label='Exits via the centre',
        kind='style',
        fmt='{:.0f}%',
        left='less central',
        right='more central',
    ),
    dict(
        col='exit_right_pct',
        label='Exits via the right',
        kind='style',
        fmt='{:.0f}%',
        left='less right',
        right='more right',
    ),
    dict(
        col='episodes_pm',
        label='Build-up episodes per match',
        kind='context',
        fmt='{:.0f}',
        left='fewer restarts deep',
        right='more restarts deep',
        note='low = rarely has to restart from its own third',
    ),
    dict(
        col='pressed_pct',
        label='Episodes with visible opponent pressure',
        kind='context',
        fmt='{:.1f}%',
        left='rarely',
        right='often',
        note='events-only proxy (attempted tackles, challenges, fouls); sparse',
    ),
]

def fig_league_context(ep, D, team, spec=None):
    """Build-up league-context infographic, interactive (plotly): hover a dot for team, value and rank."""
    from fmptool.common import display as gd
    n = ep.team.nunique()
    return gd.fig_league_context(
        team_table(ep, D),
        team,
        spec or LEAGUE_CONTEXT_SPEC,
        title=gc.titled(f'{gc.display_name(team)}: build-up in league context'),
        subtitle=f'Own-third possession (set pieces and first 10 s after a regain excluded). Each dot is one of {n} '
                 'teams - hover for details.',
    )

def plot_league_context(ep, D, team, spec=None):
    """Build-up league-context infographic (static, matplotlib) - see display.plot_league_context."""
    from fmptool.common import display as gd
    n = ep.team.nunique()
    return gd.plot_league_context(team_table(ep, D), team, spec or LEAGUE_CONTEXT_SPEC,
                                  title=gc.titled(f'{gc.display_name(team)}: build-up in league context'),
                                  subtitle=f'Own-third possession (set pieces and first 10 s after a regain excluded). '
                                           f'Each dot is one of {n} teams.')


# ------------------------------------------------------------------ two-axis build-up profile (league percentiles)
PROFILE_X = (
    'Patience',
    [('passes_per_episode', +1), ('short_exit_pct', +1), ('gk_short_pct', +1), ('went_long_pct', -1)],
)
PROFILE_Y = (
    'Effectiveness',
    [('progress_pct', +1), ('reach_final_third_pct', +1), ('lost_short_pct', -1), ('opp_xg_after_loss_pm', -1)],
)
PROFILE_QUADRANTS = {
    'tr': 'Patient and effective',
    'tl': 'Direct and effective',
    'br': 'Patient, loose',
    'bl': 'Direct, ineffective',
}

def profile_table(ep, D):
    """Patience and Effectiveness per team: composite score (mean z-score) and league percentile (0-100)."""
    from fmptool.common import display as gd
    tab = team_table(ep, D); out = {}
    for nm, spec in (PROFILE_X, PROFILE_Y):
        s, p, _ = gd.composite_scores(tab, spec); out[f'{nm.lower()}_score'] = s; out[f'{nm.lower()}_pct'] = p
    return pd.DataFrame(out).round(2).sort_values('effectiveness_pct', ascending=False)

def fig_buildup_profile(ep, D, team, logos=None):
    """Interactive two-axis map: build-up Patience (x) vs Effectiveness (y), each a league percentile of a composite
    index. logos: {team (data name): image path} - teams without one are shown as dots."""
    from fmptool.common import display as gd
    lab = {c: METRIC_LABELS.get(c, c).split(' (')[0] for c, _ in PROFILE_X[1] + PROFILE_Y[1]}
    short = {
        'passes_per_episode': 'passes per episode',
        'short_exit_pct': '% exits short',
        'gk_short_pct': '% goal kicks short',
        'went_long_pct': '% ending long',
        'progress_pct': '% controlled exits',
        'reach_final_third_pct': '% reaching final third',
        'lost_short_pct': '% lost short',
        'opp_xg_after_loss_pm': 'opp. xG after losses / match',
    }
    return gd.fig_profile_map(
        team_table(ep, D),
        team,
        PROFILE_X,
        PROFILE_Y,
        title=gc.titled('Patient vs effective build-up'),
        subtitle='League percentile of each composite index (50 = league midpoint) · hover a team for the metrics '
                 'behind it',
        quadrants=PROFILE_QUADRANTS,
        logos=logos,
        labels=short,
    )


# ------------------------------------------------------------------ passing network
PN_LIMITS = {'own third': gc.THIRD1, 'own half': 50.0}
ROLE_ABBR = {
    'goalkeeper': 'GK', 'centre-back': 'CB', 'left centre-back': 'LCB', 'right centre-back': 'RCB',
    'left-back': 'LB', 'right-back': 'RB', 'left wing-back': 'LWB', 'right wing-back': 'RWB',
    'defensive midfielder': 'DM', 'left defensive midfielder': 'LDM', 'right defensive midfielder': 'RDM',
    'central midfielder': 'CM', 'left central midfielder': 'LCM', 'right central midfielder': 'RCM',
    'left midfielder': 'LM', 'right midfielder': 'RM', 'attacking midfielder': 'AM',
    'left attacking midfielder': 'LAM', 'right attacking midfielder': 'RAM', 'left winger': 'LW',
    'right winger': 'RW', 'left forward': 'LF', 'right forward': 'RF', 'striker': 'ST',
    'left striker': 'LS', 'right striker': 'RS',
}


def _surname(name):
    return name.split('. ', 1)[-1] if isinstance(name, str) else ''


def buildup_passes(D, team, limit=gc.THIRD1, include_transition=False):
    """Completed open-play passes that start AND end before x = `limit` (own third: 33.3, own half: 50).
    Receiver = next own-team on-ball player in the sequence. Set-piece sequences excluded; the first 10 s after an
    open-play regain (attacking transition) excluded unless include_transition. Goal kicks and keeper passes count."""
    t = D['touches']
    o = t[t.own & (t.team == team)]
    nxt = o.groupby('seq_id')[['playerName', 'role']].shift(-1)
    p = o[(o.typeId == 1) & (o.outcome == 1)].assign(receiver=nxt.playerName, receiver_role=nxt.role)
    keep = ~p.set_piece & (p.x < limit) & (p.q_end_x < limit) & p.receiver.notna() & (p.playerName != p.receiver)
    if not include_transition:
        keep &= p.phase != 'att_transition'
    return p[keep]


def team_roles(D, team, n=11):
    """The `n` positional roles the team played most minutes in (for Inter: the 3-5-2)."""
    s = D['segments']
    return s[s.team == team].groupby('role').sec.sum().nlargest(n).index.tolist()


def _graph(p, k_from, k_to, min_pair):
    """Nodes (average location of passes made + received, involvements) and DIRECTED edges a -> b (passer -> receiver);
    an edge is kept when that direction alone has >= `min_pair` passes ('reverse' = passes the other way)."""
    loc = pd.concat(
        [
            p[[k_from, 'x', 'y']].set_axis(['key', 'x', 'y'], axis=1),
            p[[k_to, 'q_end_x', 'q_end_y']].set_axis(['key', 'x', 'y'], axis=1),
        ]
    )
    nodes = loc.groupby('key').agg(x=('x', 'mean'), y=('y', 'mean'), involvements=('x', 'size'))
    nodes['passes'] = p.groupby(k_from).size()
    nodes['received'] = p.groupby(k_to).size()
    nodes = nodes.fillna({'passes': 0, 'received': 0})
    q = p[p[k_from] != p[k_to]]
    edges = q.groupby([k_from, k_to]).size().rename('n').to_frame().rename_axis(['a', 'b'])   # directed: a passes to b
    edges['reverse'] = [edges.n.get((b, a), 0) for a, b in edges.index]                   # passes b -> a
    edges['share_pct'] = edges.n / len(p) * 100
    return nodes, edges[edges.n >= min_pair].sort_values('n', ascending=False)


def pass_network(D, team, limit=gc.THIRD1, min_minutes=450, min_involvements=10, min_pair=5,
                 include_transition=False):
    """Player version of the network. Returns (passes, nodes, edges); nodes = players with >= `min_minutes` played and
    >= `min_involvements`; edges = directed passer -> receiver links with >= `min_pair` passes."""
    p = buildup_passes(D, team, limit, include_transition)
    seg = D['segments']
    mins = seg[seg.team == team].groupby('player').sec.sum() / 60
    nodes, _ = _graph(p, 'playerName', 'receiver', min_pair)
    nodes['minutes'] = mins.reindex(nodes.index).fillna(0)
    roles = pd.concat([p[['playerName', 'role']].set_axis(['k', 'role'], axis=1),
                       p[['receiver', 'receiver_role']].set_axis(['k', 'role'], axis=1)]).dropna()
    nodes['role'] = roles.groupby('k').role.agg(lambda v: v.mode().iat[0])
    nodes['share_pct'] = nodes.involvements / (2 * len(p)) * 100
    nodes['per90'] = nodes.involvements / nodes.minutes.clip(lower=1) * 90
    nodes = nodes[(nodes.minutes >= min_minutes) & (nodes.involvements >= min_involvements)]
    nodes = nodes.sort_values('involvements', ascending=False)
    pr = p[p.playerName.isin(nodes.index) & p.receiver.isin(nodes.index)]
    _, edges = _graph(pr, 'playerName', 'receiver', min_pair)
    edges['share_pct'] = edges.n / len(p) * 100
    return p, nodes.rename_axis('player'), edges


def role_occupancy(p):
    """Who filled each role in these passes: % of the role's involvements per player (role, player) -> pct."""
    inv = pd.concat([p[['role', 'playerName']], p[['receiver_role', 'receiver']].set_axis(['role', 'playerName'], axis=1)])
    return inv.groupby('role').playerName.value_counts(normalize=True) * 100


def role_network(D, team, limit=gc.THIRD1, roles=None, split=(), min_share=15, min_pair=5, min_involvements=10,
                 include_transition=False):
    """Network by position: one node per role in `roles` (default: the team's 11 most played), whoever filled it.
    Roles in `split` are broken into one node per player with >= `min_share`% of that role (the role's remaining
    passes are left out of that view); positions with < `min_involvements` (e.g. strikers in the own third) are
    dropped. Returns (passes, nodes, edges)."""
    p = buildup_passes(D, team, limit, include_transition)
    roles = roles or team_roles(D, team)
    p = p[p.role.isin(roles) & p.receiver_role.isin(roles)].copy()
    occ = role_occupancy(p)

    def key(r, pl):
        if r not in split:
            return r
        return f'{r}|{pl}' if occ.get((r, pl), 0) >= min_share else None

    p['k_from'] = [key(r, pl) for r, pl in zip(p.role, p.playerName)]
    p['k_to'] = [key(r, pl) for r, pl in zip(p.receiver_role, p.receiver)]
    q = p[p.k_from.notna() & p.k_to.notna()]
    nodes, _ = _graph(q, 'k_from', 'k_to', min_pair)
    nodes = nodes[nodes.involvements >= min_involvements]
    q = q[q.k_from.isin(nodes.index) & q.k_to.isin(nodes.index)]
    _, edges = _graph(q, 'k_from', 'k_to', min_pair)
    nodes['role'] = [k.split('|')[0] for k in nodes.index]
    nodes['player'] = [k.split('|')[1] if '|' in k else occ.loc[k].index[0] for k in nodes.index]
    nodes['occupancy'] = [
        f'{nodes.at[k, "player"]} (split view)' if '|' in k
        else ', '.join(f'{pl} {v:.0f}%' for pl, v in occ.loc[k].head(4).items())
        for k in nodes.index
    ]
    nodes['per_match'] = nodes.involvements / p.match_id.nunique()
    edges['share_pct'] = edges.n / len(p) * 100
    return p, nodes.sort_values('involvements', ascending=False), edges


def _label_positions(x, y, names, size):
    """Pick a label side (above / below / right / left) for each node that keeps the label clear of the other nodes
    and of labels already placed. Works in metres; label box approximated from the name length."""
    xm, ym, r = np.asarray(x) * 1.05, np.asarray(y) * .68, np.asarray(size) * .09      # node radius ~ in metres
    opts = {'top center': (0, 1), 'bottom center': (0, -1), 'middle right': (1, 0), 'middle left': (-1, 0)}
    placed, out = [], []
    for i in np.argsort(-np.asarray(size)):                   # biggest nodes choose first
        w, h = len(names[i]) * .75, 1.6
        best, cost_best, bb = 'top center', np.inf, None
        for k, (sx, sy) in opts.items():
            cx = xm[i] + sx * (r[i] + w / 2 + .3); cy = ym[i] + sy * (r[i] + h / 2 + .2)
            box = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
            ov = lambda b: max(0, min(box[1], b[1]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[2], b[2]))
            cost = sum(ov((xm[j] - r[j], xm[j] + r[j], ym[j] - r[j], ym[j] + r[j])) for j in range(len(xm)) if j != i)
            cost += sum(ov(b) for b in placed) * 2 + (0 if k == 'top center' else .01)
            if cost < cost_best: best, cost_best, bb = k, cost, box
        placed.append(bb); out.append((i, best))
    return [p for _, p in sorted(out)]


EDGE_RGB = (134, 182, 239)
_LABEL_ANCHOR = {   # node label placement (px offsets from the node centre) for each _label_positions option
    'top center': lambda s: dict(yanchor='bottom', yshift=s / 2 + 1),
    'bottom center': lambda s: dict(yanchor='top', yshift=-s / 2 - 1),
    'middle right': lambda s: dict(xanchor='left', xshift=s / 2 + 2),
    'middle left': lambda s: dict(xanchor='right', xshift=-s / 2 - 2),
}


def _links(edges):
    """Drawable links from the directed edges: (a, b, width_n, a->b, b->a, both). A pair where both directions have
    >= min_pair passes becomes ONE double-headed link whose width = passes both ways; otherwise a one-way arrow."""
    keys, out = set(edges.index), []
    for (a, b), r in edges.iterrows():
        if (b, a) in keys:
            if a > b: continue                              # draw each two-way pair once
            out.append((a, b, int(r.n + r.reverse), int(r.n), int(r.reverse), True))
        else:
            out.append((a, b, int(r.n), int(r.n), int(r.reverse), False))
    return sorted(out, key=lambda t: -t[2])


def _draw_network(fig, nodes, edges, labels, hovers, scale):
    """Directed network: a one-way arrow passer -> receiver when only that direction has >= min_pair passes, one
    double-headed line when both do (width / opacity ~ passes on the link), invisible hover markers, nodes."""
    import plotly.graph_objects as go
    nmax, imax = scale
    size = 14 + 34 * np.sqrt(np.minimum(nodes.involvements / imax, 1))
    links = _links(edges)
    mx, my, mt = [], [], []
    for a, b, n, ab, ba, both in links[::-1]:              # thickest last = on top
        xa, ya, xb, yb = nodes.at[a, 'x'], nodes.at[a, 'y'], nodes.at[b, 'x'], nodes.at[b, 'y']
        w = min(n / nmax, 1); wd = 1 + 7 * w
        fig.add_annotation(
            x=xb, y=yb, ax=xa, ay=ya, xref='x', yref='y', axref='x', ayref='y', text='', showarrow=True,
            arrowside='end+start' if both else 'end', arrowhead=2, startarrowhead=2,
            arrowsize=max(.55, min(1.4, 3.2 / wd)), startarrowsize=max(.55, min(1.4, 3.2 / wd)), arrowwidth=wd,
            arrowcolor='rgba({},{},{},{:.2f})'.format(*EDGE_RGB, .4 + .55 * w),
            standoff=size[b] / 2 + 1, startstandoff=size[a] / 2 + (1 if both else 0),
        )
        mx.append((xa + xb) / 2); my.append((ya + yb) / 2)
        mt.append((f'<b>{labels[a]} ↔ {labels[b]}</b>: {n} passes' if both else f'<b>{labels[a]} → {labels[b]}</b>: {n} passes')
                  + f'<br>{labels[a]} → {labels[b]}: {ab}<br>{labels[b]} → {labels[a]}: {ba}')
    fig.add_trace(go.Scatter(x=mx, y=my, mode='markers', marker=dict(size=12, opacity=0), text=mt,
                             hovertemplate='%{text}<extra></extra>', showlegend=False))
    plain = [labels[k] for k in nodes.index]
    pos = _label_positions(nodes.x.values, nodes.y.values, plain, size.values)
    for k, ps, sz in zip(nodes.index, pos, size.values):       # labels as annotations: drawn above the arrows
        fig.add_annotation(x=nodes.at[k, 'x'], y=nodes.at[k, 'y'], text=labels.get(f'_html_{k}', labels[k]),
                           showarrow=False, **_LABEL_ANCHOR[ps](sz), font=dict(size=11, color=C['ink']),
                           bgcolor='rgba(252,252,251,0.85)', borderpad=1)
    fig.add_trace(
        go.Scatter(
            x=nodes.x, y=nodes.y, mode='markers',
            marker=dict(size=size, color=C['blue'], line=dict(color='white', width=2)),
            customdata=[hovers[k] for k in nodes.index], hovertemplate='%{customdata}<extra></extra>', showlegend=False,
        )
    )
    return fig


def _partners(edges, labels, k, n=3):
    """'passes most to: ... · receives most from: ...' for node k."""
    e = edges.reset_index()
    out = e[e.a == k].head(n); inn = e[e.b == k].head(n)
    s = []
    if len(out): s.append('passes most to: ' + ', '.join(f'{labels[b]} ({c})' for b, c in zip(out.b, out.n)))
    if len(inn): s.append('receives most from: ' + ', '.join(f'{labels[a]} ({c})' for a, c in zip(inn.a, inn.n)))
    return '<br>'.join(s)


def fig_pass_network(D, team, limit=gc.THIRD1, by='role', min_pair=5, min_minutes=450, min_involvements=10,
                     include_transition=False):
    """Static (non-filterable) build-up passing network on the own half - for PNG export; the interactive version with
    a player checklist is pass_network_widget.
    by='role': one dot per position of the team's 11 most played roles (all players who filled it), labelled with its
    most frequent player. by='player': one dot per player with >= `min_minutes`."""
    from fmptool.common import plotting as gp
    zone = _zone(limit)
    if by == 'player':
        p, nodes, edges = pass_network(D, team, limit, min_minutes, min_involvements, min_pair, include_transition)
        labels = {k: _surname(k) for k in nodes.index}
        hovers = {
            k: f'<b>{k}</b> · {r.role}<br>{int(r.minutes)} min · {int(r.passes)} passes, {int(r.received)} received'
            f'<br>{r.share_pct:.0f}% of involvements · {r.per90:.1f} per 90'
            + (f'<br>{_partners(edges, labels, k)}' if len(edges) else '')
            for k, r in nodes.iterrows()
        }
        what = f'players with ≥{min_minutes} min'
    else:
        roles = team_roles(D, team)
        p, nodes, edges = role_network(D, team, limit, roles, (), 15, min_pair, min_involvements, include_transition)
        ab = {k: ROLE_ABBR.get(r, r) for k, r in nodes.role.items()}
        labels = {k: f'{ab[k]} {_surname(nodes.at[k, "player"])}' for k in nodes.index}
        labels.update({f'_html_{k}': f'<span style="color:{C["grey"]}">{ab[k]}</span> {_surname(nodes.at[k, "player"])}'
                       for k in nodes.index})
        hovers = {
            k: f'<b>{r.role}</b> · {r.occupancy}<br>{int(r.passes)} passes, {int(r.received)} received'
            f' · {r.per_match:.1f} involvements per match'
            + (f'<br>{_partners(edges, labels, k)}' if len(edges) else '')
            for k, r in nodes.iterrows()
        }
        what = 'positions = the 11 most played roles, labelled with the most frequent player'
        if len(nodes) < len(roles):
            what += f' ({len(nodes)} shown, positions with fewer than {min_involvements} involvements left out)'
    fig = _network_pitch(team, limit, zone, min_pair, extra=f'<br><sup>{what}</sup>',
                         n=f'n={len(p)}, {p.match_id.nunique()} matches')
    scale = (max([t[2] for t in _links(edges)], default=1), nodes.involvements.max())
    return _draw_network(fig, nodes, edges, labels, hovers, scale)


def _zone(limit):
    return 'own third' if limit <= gc.THIRD1 + 1e-6 else ('own half' if limit == 50 else f'x < {limit:.0f}')


def _network_pitch(team, limit, zone, min_pair, extra='', n=None, height=640):
    from fmptool.common import plotting as gp
    fig = gp.plotly_pitch(
        half=True,
        height=height,
        title=gc.titled(f'{gc.display_name(team)}: build-up passing network, passes inside the {zone}'
                        + (f' ({n})' if n else ''))
        + f'<br><sup>dot = average position of passes and receptions · size = involvements · '
        f'arrow = passer → receiver (≥{min_pair} passes that way; double arrow = both ways) · width = passes on the link</sup>' + extra,
    )
    if limit < 50:  # mark the cut-off when it's not a pitch line already
        fig.add_shape(type='line', x0=limit, x1=limit, y0=0, y1=100, line=dict(color=C['blue'], width=1.5, dash='dot'),
                      layer='below')
    return fig


def pass_network_table(D, team, limit=gc.THIRD1, n=10, by='role', **kw):
    """Top directed passing links of the build-up network (passer -> receiver, with the reverse count)."""
    if by == 'player':
        _, _, edges = pass_network(D, team, limit, **kw)
        lab = lambda k: k
    else:
        _, nodes, edges = role_network(D, team, limit, **kw)
        lab = lambda k: f'{ROLE_ABBR.get(k, k)} ({_surname(nodes.at[k, "player"])})'
    t = edges.head(n).reset_index()
    t['link'] = [f'{lab(a)} → {lab(b)}' for a, b in zip(t.a, t.b)]
    return t[['link', 'n', 'reverse', 'share_pct']].rename(columns={'n': 'passes'}).set_index('link').round(1)


def pass_involvement(D, team, limit=gc.THIRD1, include_keeper=False, include_transition=False, min_minutes=270):
    """Players most involved in the build-up passing (same passes as the network: completed open-play passes that start
    and end before `limit`): passes made and received, as totals and per 90 league minutes, total = made + received;
    sorted by total per 90. Players under `min_minutes` are left out (per-90 rates on a few minutes are noise), and so
    are keepers (main position goalkeeper) unless include_keeper."""
    p = buildup_passes(D, team, limit, include_transition)
    seg = D['segments'][D['segments'].team == team]
    main_role = seg.groupby(['player', 'role']).sec.sum().reset_index().sort_values('sec').groupby('player').role.last()
    tab = pd.DataFrame({'made': p.groupby('playerName').size(), 'received': p.groupby('receiver').size()})
    tab = tab.fillna(0).astype(int)
    tab['total'] = tab.made + tab.received
    tab['position'] = main_role.reindex(tab.index)
    tab['minutes'] = (seg.groupby('player').sec.sum() / 60).reindex(tab.index).fillna(0).round().astype(int)
    for c in ('made', 'received', 'total'):
        tab[f'{c}_p90'] = tab[c] / tab.minutes.clip(lower=1) * 90
    tab = tab[tab.minutes >= min_minutes]
    if not include_keeper:
        tab = tab[tab.position != 'goalkeeper']
    tab.index.name = 'player'
    return tab.sort_values(['total_p90', 'total'], ascending=False)


def pass_network_league(D, limit=gc.THIRD1, include_transition=False):
    """League context for the network, one row per team: build-up passes per match, % involving the keeper,
    % between keeper / centre-backs only (closed back circuit), % forward (>5 m towards goal) and backward."""
    rows = []
    m = D['matches']
    for tm in sorted(D['touches'].team.dropna().unique()):
        p = buildup_passes(D, tm, limit, include_transition)
        n = ((m.home == tm) | (m.away == tm)).sum()
        back = lambda r: r.fillna('').str.contains('centre-back|goalkeeper')
        gk = p.is_gk.astype(bool) | p.receiver_role.eq('goalkeeper')
        dx = p.q_end_x - p.x
        rows.append(
            dict(
                team=tm,
                passes_pm=len(p) / n,
                gk_involved_pct=gk.mean() * 100,
                back_circuit_pct=(back(p.role) & back(p.receiver_role)).mean() * 100,
                forward_pct=(dx > 5).mean() * 100,
                backward_pct=(dx < -5).mean() * 100,
            )
        )
    return pd.DataFrame(rows).set_index('team')


# ------------------------------------------------------------------ passing network widget (player checklist)
ROLE_ORDER = [
    'goalkeeper', 'right centre-back', 'centre-back', 'left centre-back', 'right-back', 'left-back',
    'right wing-back', 'left wing-back', 'right defensive midfielder', 'defensive midfielder',
    'left defensive midfielder', 'right central midfielder', 'central midfielder', 'left central midfielder',
    'right midfielder', 'left midfielder', 'right attacking midfielder', 'attacking midfielder',
    'left attacking midfielder', 'right winger', 'left winger', 'right forward', 'left forward', 'right striker',
    'striker', 'left striker',
]


def pass_network_data(D, team, limit=gc.THIRD1, xi_overrides=None, include_transition=False):
    """Compact data behind the widget: build-up passes between the team's 11 most played roles, aggregated by
    (passer, passer role, receiver, receiver role) with coordinate sums, plus the player list (XI first)."""
    from fmptool.gamemodel import lineup as gl
    roles = team_roles(D, team)
    p = buildup_passes(D, team, limit, include_transition)
    p = p[p.role.isin(roles) & p.receiver_role.isin(roles)]
    g = (
        p.groupby(['playerName', 'role', 'receiver', 'receiver_role'])
        .agg(n=('x', 'size'), sx0=('x', 'sum'), sy0=('y', 'sum'), sx1=('q_end_x', 'sum'), sy1=('q_end_y', 'sum'))
        .reset_index()
    )
    seg = D['segments'][D['segments'].team == team]
    main_role = seg.groupby(['player', 'role']).sec.sum().reset_index().sort_values('sec').groupby('player').role.last()
    mins = seg.groupby('player').sec.sum() / 60
    xi = gl.common_xi(D, team, roles=[r for r in ROLE_ORDER if r in roles], overrides=xi_overrides)
    xi_names = [x for x in xi.player if isinstance(x, str)]
    xi_role = dict(zip(xi.player, xi.role))
    order = {r: i for i, r in enumerate(ROLE_ORDER)}
    names = sorted(set(g.playerName) | set(g.receiver))
    players = []
    for nm in names:
        r = xi_role.get(nm, main_role.get(nm, ''))
        players.append(dict(name=nm, label=_surname(nm), role=r, abbr=ROLE_ABBR.get(r, r), minutes=round(mins.get(nm, 0)),
                            xi=nm in xi_role, _o=(0 if nm in xi_role else 1, order.get(r, 99), -mins.get(nm, 0))))
    players.sort(key=lambda d: d.pop('_o'))
    dup = pd.Series([p['label'] for p in players]).duplicated(keep=False).values
    for pl, d in zip(players, dup):
        if d: pl['label'] = pl['name']                    # e.g. L. Martínez vs Josep Martínez
    rows = [[a, ra, b, rb, int(n), round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
            for a, ra, b, rb, n, x0, y0, x1, y1 in g.itertuples(index=False)]
    return dict(rows=rows, players=players, n_matches=int(p.match_id.nunique()), missing_xi=len(xi_names) < len(roles))


class PassNetworkWidget:
    """Interactive passing network + player checklist. Shows itself in Jupyter (sandboxed iframe); .fragment() gives
    the <div>+<script> for the HTML report (expects plotly.js already loaded on the page)."""

    def __init__(self, fragment_html, title, subtitle, height):
        self._frag, self.title, self.subtitle, self.height = fragment_html, title, subtitle, height

    def fragment(self):
        return self._frag

    def standalone(self):
        from plotly.offline import get_plotlyjs_version
        return (
            '<!DOCTYPE html><html><head><meta charset="utf-8">'
            f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script></head>'
            '<body style="margin:0;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f'<div style="font-size:15px;color:#0b0b0b;margin:6px 4px 0">{self.title}</div>'
            f'<div style="font-size:12px;color:#52514e;margin:2px 4px 4px">{self.subtitle}</div>'
            f'{self._frag}</body></html>'
        )

    def save(self, path):
        open(path, 'w', encoding='utf-8').write(self.standalone())
        return path

    def _repr_html_(self):
        import html as _h
        return (f'<iframe srcdoc="{_h.escape(self.standalone(), quote=True)}" '
                f'style="width:100%;height:{self.height + 70}px;border:0"></iframe>')


_PN_JS = r"""
(function(){
const D = __DATA__, root = document.getElementById('__ID__');
const plot = root.querySelector('.pn-plot'), list = root.querySelector('.pn-list'), status = root.querySelector('.pn-status');
const sel = new Set(D.players.filter(p => p.xi).map(p => p.name));
const label = {}; D.players.forEach(p => label[p.name] = p.label);
let scale = null;
const surname = n => label[n] || n;  // '+1' on a label = another selected player has >= minShare% of that position

function compute(){
  const nodes = {}, occ = {}, pairs = {}; let total = 0; const matches = 0;
  for (const [a, ra, b, rb, n, sx0, sy0, sx1, sy1] of D.rows){
    if (!sel.has(a) || !sel.has(b)) continue;
    total += n;
    const A = nodes[ra] = nodes[ra] || {inv:0, sx:0, sy:0, passes:0, rec:0};
    A.inv += n; A.sx += sx0; A.sy += sy0; A.passes += n;
    const B = nodes[rb] = nodes[rb] || {inv:0, sx:0, sy:0, passes:0, rec:0};
    B.inv += n; B.sx += sx1; B.sy += sy1; B.rec += n;
    (occ[ra] = occ[ra] || {})[a] = (occ[ra][a] || 0) + n;
    (occ[rb] = occ[rb] || {})[b] = (occ[rb][b] || 0) + n;
    if (ra !== rb){ const k = ra + '||' + rb; pairs[k] = (pairs[k] || 0) + n; }   // directed: passer role -> receiver role
  }
  const keep = Object.keys(nodes).filter(r => nodes[r].inv >= D.minInv);
  keep.forEach(r => { const o = nodes[r]; o.x = o.sx / o.inv; o.y = o.sy / o.inv;
    o.occ = Object.entries(occ[r]).sort((u, v) => v[1] - u[1]); o.main = o.occ[0][0];
    o.others = o.occ.slice(1).filter(v => v[1] >= D.minShare / 100 * o.inv).length; });
  const edges = Object.entries(pairs).map(([k, n]) => { const [a, b] = k.split('||'); return {a, b, n, rev:pairs[b + '||' + a] || 0}; })
    .filter(e => e.n >= D.minPair && keep.includes(e.a) && keep.includes(e.b)).sort((u, v) => v.n - u.n);
  return {nodes, keep, edges, total};
}

// one double-headed link when both directions reach minPair (width = passes both ways), else a one-way arrow
function links(edges){
  const has = new Set(edges.map(e => e.a + '||' + e.b)), out = [];
  for (const e of edges){
    if (has.has(e.b + '||' + e.a)){ if (e.a > e.b) continue; out.push({a:e.a, b:e.b, n:e.n + e.rev, ab:e.n, ba:e.rev, both:true}); }
    else out.push({a:e.a, b:e.b, n:e.n, ab:e.n, ba:e.rev, both:false});
  }
  return out.sort((u, v) => v.n - u.n);
}

function labelPositions(xs, ys, names, size){
  const xm = xs.map(v => v * 1.05), ym = ys.map(v => v * .68), r = size.map(s => s * .09);
  const opts = [['top center', 0, 1], ['bottom center', 0, -1], ['middle right', 1, 0], ['middle left', -1, 0]];
  const placed = [], out = new Array(xs.length);
  const idx = [...xs.keys()].sort((i, j) => size[j] - size[i]);
  const ov = (a, b) => Math.max(0, Math.min(a[1], b[1]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[2], b[2]));
  for (const i of idx){
    const w = names[i].length * .75, h = 1.6; let best = 'top center', cb = Infinity, bb = null;
    for (const [k, sx, sy] of opts){
      const cx = xm[i] + sx * (r[i] + w / 2 + .3), cy = ym[i] + sy * (r[i] + h / 2 + .2);
      const box = [cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2];
      let c = 0; xs.forEach((_, j) => { if (j !== i) c += ov(box, [xm[j] - r[j], xm[j] + r[j], ym[j] - r[j], ym[j] + r[j]]); });
      placed.forEach(b => c += 2 * ov(box, b)); if (k !== 'top center') c += .01;
      if (c < cb){ cb = c; best = k; bb = box; }
    }
    placed.push(bb); out[i] = best;
  }
  return out;
}

let touchN = 0, touchMax = null;
function touchLayer(anns){
  // zone shading from D.touch = {player: [counts per cell, depth band-major]}, cells D.tx (depth) x D.ty (lanes)
  if (!D.touch) return [];
  const nx = D.tx.length - 1, ny = D.ty.length - 1, h = new Array(nx * ny).fill(0);
  for (const p of sel){ const c = D.touch[p]; if (c) c.forEach((v, i) => h[i] += v); }
  touchN = h.reduce((a, b) => a + b, 0); const sh = h.map(v => touchN ? v / touchN : 0);
  if (touchMax === null) touchMax = Math.max(1e-9, ...sh);            // shading scale fixed to the default view
  const out = [], lo = [247, 246, 243], hi = [150, 149, 144];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++){
    const v = sh[i * ny + j], t = Math.min(v / touchMax, 1);
    const col = 'rgb(' + lo.map((a, k) => Math.round(a + (hi[k] - a) * t)).join(',') + ')';
    const xa = D.tx[i], xb = D.tx[i + 1], ya = D.ty[j], yb = D.ty[j + 1];
    out.push({x:[xa, xb, xb, xa, xa], y:[ya, ya, yb, yb, ya], mode:'lines', fill:'toself', fillcolor:col,
              line:{color:'#fcfcfb', width:2}, hoveron:'fills', hoverinfo:'text', showlegend:false,
              text:`${(100 * v).toFixed(0)}% of the selected players' build-up touches`});
    anns.push({x:xa + .8, y:yb - 1.2, text:`${(100 * v).toFixed(0)}%`, showarrow:false, xanchor:'left', yanchor:'top',
               font:{size:10, color:'#52514e'}});
  }
  D.lanes.forEach((ln, j) => {                     // lane totals in the right margin
    let v = 0; for (let i = 0; i < nx; i++) v += sh[i * ny + j];
    anns.push({x:1, xref:'paper', xanchor:'left', xshift:10, y:(D.ty[j] + D.ty[j + 1]) / 2, yref:'y', showarrow:false,
               align:'left', text:`${ln}<br><b>${(100 * v).toFixed(0)}%</b> of touches`, font:{size:11, color:'#52514e'}});
  });
  return out;
}

function draw(){
  const {nodes, keep, edges, total} = compute();
  if (!scale) scale = [Math.max(1, ...links(edges).map(L => L.n)), Math.max(1, ...keep.map(r => nodes[r].inv))];
  const lab = r => (D.abbr[r] || r) + ' ' + surname(nodes[r].main) + (nodes[r].others ? ' +' + nodes[r].others : '');
  const size = {}; keep.forEach(r => size[r] = 14 + 34 * Math.sqrt(Math.min(nodes[r].inv / scale[1], 1)));
  const traces = [], anns = [], mx = [], my = [], mt = [];
  for (const L of links(edges).reverse()){          // thickest last = on top
    const A = nodes[L.a], B = nodes[L.b], w = Math.min(L.n / scale[0], 1), wd = 1 + 7 * w, as = Math.max(.55, Math.min(1.4, 3.2 / wd));
    anns.push({x:B.x, y:B.y, ax:A.x, ay:A.y, xref:'x', yref:'y', axref:'x', ayref:'y', text:'', showarrow:true,
               arrowside:L.both ? 'end+start' : 'end', arrowhead:2, startarrowhead:2, arrowsize:as, startarrowsize:as, arrowwidth:wd,
               arrowcolor:`rgba(${D.edgeRgb},${(.4 + .55 * w).toFixed(2)})`, standoff:size[L.b] / 2 + 1, startstandoff:size[L.a] / 2 + (L.both ? 1 : 0)});
    mx.push((A.x + B.x) / 2); my.push((A.y + B.y) / 2);
    const la = lab(L.a), lb = lab(L.b);
    mt.push((L.both ? `<b>${la} ↔ ${lb}</b>` : `<b>${la} → ${lb}</b>`) + `: ${L.n} passes (${(100 * L.n / total).toFixed(1)}%)`
            + `<br>${la} → ${lb}: ${L.ab}<br>${lb} → ${la}: ${L.ba}`);
  }
  traces.push({x:mx, y:my, mode:'markers', marker:{size:12, opacity:0}, text:mt, hovertemplate:'%{text}<extra></extra>', showlegend:false});
  const xs = keep.map(r => nodes[r].x), ys = keep.map(r => nodes[r].y);
  const sz = keep.map(r => size[r]);
  const plain = keep.map(lab);
  const hov = keep.map(r => { const o = nodes[r], tot = o.occ.reduce((s, v) => s + v[1], 0);
    const to = edges.filter(e => e.a === r).slice(0, 3).map(e => `${lab(e.b)} (${e.n})`).join(', ');
    const from = edges.filter(e => e.b === r).slice(0, 3).map(e => `${lab(e.a)} (${e.n})`).join(', ');
    const part = [to && `passes most to: ${to}`, from && `receives most from: ${from}`].filter(Boolean).join('<br>');
    return `<b>${r}</b> · ` + o.occ.slice(0, 4).map(([p, c]) => `${p} ${(100 * c / tot).toFixed(0)}%`).join(', ')
      + `<br>${o.passes} passes, ${o.rec} received` + (part ? `<br>${part}` : ''); });
  const pos = labelPositions(xs, ys, plain, sz);
  const anchor = {'top center': s => ({yanchor:'bottom', yshift:s / 2 + 1}), 'bottom center': s => ({yanchor:'top', yshift:-s / 2 - 1}),
                  'middle right': s => ({xanchor:'left', xshift:s / 2 + 2}), 'middle left': s => ({xanchor:'right', xshift:-s / 2 - 2})};
  keep.forEach((r, i) => anns.push(Object.assign({x:xs[i], y:ys[i], showarrow:false, font:{size:11, color:D.ink},
    bgcolor:'rgba(252,252,251,0.85)', borderpad:1,
    text:`<span style="color:${D.grey}">${D.abbr[r] || r}</span> ${surname(nodes[r].main)}`
         + (nodes[r].others ? ` <span style="color:${D.grey}">+${nodes[r].others}</span>` : '')}, anchor[pos[i]](sz[i]))));
  traces.push({x:xs, y:ys, mode:'markers', showlegend:false,
    marker:{size:sz, color:D.blue, line:{color:'white', width:2}}, customdata:hov, hovertemplate:'%{customdata}<extra></extra>'});
  const T = touchLayer(anns);                      // optional: share of the selected players' touches per zone
  const layout = Object.assign({}, D.fig.layout, {annotations: (D.fig.layout.annotations || []).concat(anns)});
  Plotly.react(plot, D.fig.data.concat(T, traces), layout, {displaylogo:false, responsive:true});
  status.textContent = `${total} passes between the ${sel.size} selected players · ${keep.length} positions shown`
    + (D.touch ? ` · ${touchN} build-up touches` : '');
}

function row(p){
  const el = document.createElement('label'); el.className = 'pn-row';
  el.innerHTML = `<input type="checkbox" ${sel.has(p.name) ? 'checked' : ''}><span class="pn-name">${p.label}</span>`
               + `<span class="pn-meta">${p.abbr} · ${p.minutes}′</span>`;
  el.querySelector('input').addEventListener('change', ev => { ev.target.checked ? sel.add(p.name) : sel.delete(p.name); draw(); });
  return el;
}
function head(t){ const h = document.createElement('div'); h.className = 'pn-head'; h.textContent = t; return h; }
function build(){
  list.innerHTML = '';
  const bar = document.createElement('div'); bar.className = 'pn-bar';
  [['XI', p => p.xi], ['All', p => true], ['None', p => false]].forEach(([t, f]) => {
    const b = document.createElement('button'); b.textContent = t;
    b.onclick = () => { sel.clear(); D.players.filter(f).forEach(p => sel.add(p.name)); build(); draw(); };
    bar.appendChild(b); });
  list.appendChild(bar);
  list.appendChild(head(D.xiTitle)); D.players.filter(p => p.xi).forEach(p => list.appendChild(row(p)));
  list.appendChild(head('Others, by position')); D.players.filter(p => !p.xi).forEach(p => list.appendChild(row(p)));
}
build(); draw();
})();
"""

_PN_CSS = """
<style>
.pn-wrap{display:flex;gap:14px;align-items:flex-start;font-family:inherit}
.pn-plot{flex:0 0 auto}
.pn-side{flex:0 0 230px;display:flex;flex-direction:column}
.pn-list{overflow-y:auto;border:1px solid #e1e0d9;border-radius:6px;padding:6px 8px;background:#fff}
.pn-bar{display:flex;gap:6px;margin-bottom:6px}
.pn-bar button{font:inherit;font-size:12px;padding:2px 10px;border:1px solid #e1e0d9;border-radius:4px;background:#fcfcfb;cursor:pointer}
.pn-bar button:hover{background:#eef4fc}
.pn-head{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:#52514e;margin:8px 0 3px}
.pn-row{display:flex;align-items:center;gap:6px;font-size:13px;padding:2px 0;cursor:pointer}
.pn-name{flex:1 1 auto;color:#0b0b0b}
.pn-meta{font-size:11px;color:#898781;white-space:nowrap}
.pn-status{font-size:11px;color:#52514e;margin-top:6px}
</style>
"""


LANE_GUIDES = (21.1, 36.8, 63.2, 78.9)


def pass_network_widget(D, team, limit=gc.THIRD1, xi_overrides=None, min_pair=5, min_involvements=10,
                        include_transition=False, height=640, touches=None):
    """Interactive build-up passing network by position with a player checklist on the right.
    The network is rebuilt in the browser from the passes between the CHECKED players only: arrow = passer ->
    receiver when only that direction has >= `min_pair` passes, double-headed line when both directions do (width =
    passes on the link); a dot is a position
    (the team's 11 most played roles), labelled with its most frequent selected player ('+1' = one more selected
    player has >= 15% of that position). Default selection = the most common XI (xi_overrides as in lineup.common_xi);
    the rest of the squad is listed below by position. Line widths / dot sizes keep the XI view's scale, so views
    can be compared. touches (default: on for the own-third version): shade the own third by the share of the selected
    players' build-up touches per zone (3 depth bands x 5 lanes), with lane totals on the right. The pitch is cropped
    to the zone. Returns a PassNetworkWidget (shows itself in Jupyter)."""
    import json, uuid
    data = pass_network_data(D, team, limit, xi_overrides, include_transition)
    zone = _zone(limit)
    touches = (limit <= gc.THIRD1 + 1e-6) if touches is None else touches
    fig = _network_pitch(team, limit, zone, min_pair, height=height)
    title_full = fig.layout.title.text
    x_max = limit + 1.5                                 # crop: the zone plus a little, lane totals in the right margin
    r_margin = 120 if touches else 10
    fig.update_layout(title=None, margin=dict(t=10, b=10, l=10, r=r_margin), paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(range=[-3, x_max]))
    if touches:
        fig.update_layout(shapes=[sh for sh in fig.layout.shapes if not (sh.type == 'line' and sh.x0 == sh.x1 == 50)])
        for y in LANE_GUIDES:
            fig.add_shape(type='line', x0=0, x1=x_max, y0=y, y1=y, line=dict(color='#e1e0d9', width=1, dash='dash'),
                          layer='below')
        t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'build_up')]
        tx, ty = np.linspace(0, gc.THIRD1, 4), np.array(gc.LANE_EDGES, float)
        ix = np.clip(np.digitize(o.x, tx) - 1, 0, len(tx) - 2); iy = np.clip(np.digitize(o.y, ty) - 1, 0, len(ty) - 2)
        cell = ix * (len(ty) - 1) + iy
        cnt = pd.crosstab(o.playerName, cell).reindex(columns=range((len(tx) - 1) * (len(ty) - 1)), fill_value=0)
        data.update(touch={p: [int(v) for v in r] for p, r in cnt.iterrows()}, tx=[round(v, 2) for v in tx],
                    ty=[round(min(v, 100), 2) for v in ty], lanes=list(gc.LANES))
        title_full = title_full.replace('build-up passing network,', 'build-up passing network on where build-up '
                                        'touches happen,')
    width = int((height - 20) * (x_max + 3) * 1.05 / (106 * .68)) + 20 + r_margin
    data.update(fig=json.loads(fig.to_json()), minPair=min_pair, minInv=min_involvements, minShare=15, abbr=ROLE_ABBR, edgeRgb=','.join(map(str, EDGE_RGB)),
                grey=C['grey'], ink=C['ink'], blue=C['blue'],
                xiTitle='Most common XI' + (' (analyst picks)' if xi_overrides else ''))
    uid = 'pn-' + uuid.uuid4().hex[:8]
    frag = (
        _PN_CSS
        + f'<div class="pn-wrap" id="{uid}"><div class="pn-plot" style="height:{height}px;width:{width}px"></div>'
        f'<div class="pn-side"><div class="pn-list" style="max-height:{height - 30}px"></div>'
        '<div class="pn-status"></div></div></div>'
        + '<script>' + _PN_JS.replace('__ID__', uid).replace('__DATA__', json.dumps(data, ensure_ascii=False))
        .replace('</', '<\\/') + '</script>'
    )
    import re
    parts = [re.sub(r'<[^>]+>', '', x).strip() for x in re.split(r'<br\s*/?>', title_full)]
    sub = (' '.join(parts[1:]) + (" · shading = share of the selected players' build-up touches per zone of the own "
           'third' if touches else '') + f' · {data["n_matches"]} matches · tick players to rebuild the network from '
           'the passes between them')
    return PassNetworkWidget(frag, parts[0], sub, height)
