"""Phase 1.3 - finishing (last third). Metrics for any TEAM, league context, plotly figures, last-third passing network
and the report chapter. Same conventions as progression: set-piece sequences and the first 10 s after an open-play
regain (attacking transition, part 2 of the report) are excluded; every team attacks left -> right in its own events.

Assumptions (draft, 29 Nov 2026):
- Finishing = own open-play touches at x >= 66.7 (touches.phase == 'finishing'). Attacks that started from a regain
  count once they are more than 10 s old (they are settled attacks by then); shots inside the 10 s window are left to
  the attacking-transition chapter, so nothing is counted twice.
- Open-play shots only: set-piece shots (sp), penalties (q_penalty - NOT flagged by sp) and own goals are left out.
- Shot creation = the action just before the shot (previous on-ball event of either team). Opta logs no receptions,
  so 'own action / carry' means the shooter's own previous event (dribble, recovery), not a carry after a pass: a pass
  received and carried before the shot still counts as that pass.
- xGOT (post-shot xG): logistic model on the league's on-target shots (goals + saves, blocked shots, own goals and
  penalties left out) from the pre-shot xG proxy and where the shot crossed the goal line (Opta goal-mouth y / z,
  qualifiers 102 / 103). Off-target and blocked shots have xGOT = 0. No shot speed, deflection or keeper position."""
from __future__ import annotations
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc
from fmptool.gamemodel import buildup as bu
from fmptool.gamemodel import progression as pg

C, ROLE_ABBR = bu.C, bu.ROLE_ABBR
_in_box = pg._in_box
SHOT_WINDOW_S = 10.0       # 'xG within 10 s' after a box entry or cross (same sequence)
CUTBACK_X = 85.0           # cut-back: completed pass from x >= 85 outside the centre lane, played back, not a cross
GOAL_Y = (45.2, 54.8)      # Opta goal-mouth y of the posts
BAR_Z = 38.0               # Opta goal-mouth z of the crossbar (approx.)
OUT_ORDER = ['shot', 'set piece won', 'back to middle third', 'kept (stoppage)', 'lost']
OUT_COL = dict(zip(OUT_ORDER, ['#7b5ea7', C['orange'], '#9fbfe8', '#c3c2b7', C['red']]))
HOW_ORDER = ['cross', 'cut-back', 'through ball', 'pass', 'own action / carry', 'rebound / loose ball']
HOW_SLUG = dict(zip(HOW_ORDER, ['cross', 'cutback', 'through', 'pass', 'own', 'rebound']))
HOW_COL = dict(zip(HOW_ORDER, [C['orange'], C['aqua'], '#7b5ea7', C['blue'], C['yellow'], C['grey']]))
METHOD_ORDER = ['pass', 'cross', 'carry']
METHOD_COL = {'pass': C['blue'], 'cross': C['orange'], 'carry': C['aqua']}
SIDES = ['left', 'centre', 'right']
SIDE_OF_LANE = {'L wing': 'left', 'L half-space': 'left', 'Centre': 'centre', 'R half-space': 'right',
                'R wing': 'right'}
LANE_SLUG = {'L wing': 'lwing', 'L half-space': 'lhs', 'Centre': 'centre', 'R half-space': 'rhs', 'R wing': 'rwing'}
LANE_NAME = {'L wing': 'left wing', 'L half-space': 'left half-space', 'Centre': 'centre',
             'R half-space': 'right half-space', 'R wing': 'right wing'}
ZONE18_X = (gc.THIRD2, 83.3, 100.0)          # 18-zone model, final third = zones 13-18: two depth bands ...
ZONE18_Y = (0.0, 100 / 3, 200 / 3, 100.0)    # ... x three equal-width channels (Opta y = 0 is the right touchline)
ZONE18_CHANNELS = ('Right channel', 'Central channel', 'Left channel')
BEST_MIN_ENTRIES = 8        # lane x method combinations ranked in the notes: team needs >= 8 entries of that kind ...
BEST_MIN_LEAGUE = 5         # ... and the league comparison uses the teams with >= 5
STATES = ['losing', 'drawing', 'winning']
_CACHE = {}


def _cached(name, D, fn):
    """Per-D cache for the league-wide tables (the chapter asks for them many times)."""
    hit = _CACHE.get(name)
    if hit is not None and hit[0] is D['touches']: return hit[1]
    out = fn(); _CACHE[name] = (D['touches'], out); return out


def _side(y): return np.select([y > 63.2, y < 36.8], ['left', 'right'], 'centre')


def _in_zone14(x, y):
    """Zone 14 of the 18-zone model: central channel (equal thirds of the width) just outside the box, x 66.7-83.3."""
    return (x >= ZONE18_X[0]) & (x < ZONE18_X[1]) & (y >= ZONE18_Y[1]) & (y < ZONE18_Y[2])


def _open_play_shots(D):
    """Open-play shots (no set-piece shot, penalty or own goal) with their touch's sequence and phase."""
    sh, t = D['shots'], D['touches']
    s = sh[~sh.sp & ~sh.q_penalty & ~sh.q_own_goal].join(t[['seq_id', 'set_piece', 'phase', 'tsec']].add_prefix('t_'))
    return s[~s.t_set_piece.fillna(True).astype(bool)]


def _matches_per_team(D):
    m = D['matches']; return pd.concat([m.home, m.away]).value_counts()


# ------------------------------------------------------------------ xGOT (post-shot model)
def _xgot_X(s):
    lx = np.log(s.xg.clip(.005, .95) / (1 - s.xg.clip(.005, .95)))
    hx = ((s.q_goal_mouth_y - 50).abs() / ((GOAL_Y[1] - GOAL_Y[0]) / 2)).clip(0, 1)   # 0 centre .. 1 post
    hz = (s.q_goal_mouth_z / BAR_Z).clip(0, 1)                                          # 0 ground .. 1 bar
    return np.c_[lx, hx, hz, hx * hz, hx ** 2, hz ** 2, s.q_head.astype(float)]


def _logit_fit(X, y, l2=1.0, iters=40):
    Z = np.c_[np.ones(len(X)), X]; b = np.zeros(Z.shape[1]); R = l2 * np.eye(len(b)); R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ b)); W = p * (1 - p)
        b += np.linalg.solve(Z.T @ (Z * W[:, None]) + R, Z.T @ (y - p) - R @ b)
    return b


def _logit_pred(b, X): return 1 / (1 + np.exp(-np.c_[np.ones(len(X)), X] @ b))


def _auc(y, p):
    r = pd.Series(p).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_xgot(D, folds=5, seed=0):
    """Post-shot xG for every shot of the league: DataFrame (index = shots index) with on_target and xgot, plus
    .attrs['diag'] = training size and 5-fold cross-validated AUC / log-loss of pre-shot xG alone vs the xGOT model."""
    def run():
        sh = D['shots']
        on = sh.typeId.isin([15, 16]) & ~sh.q_blocked.astype(bool) & ~sh.q_own_goal & sh.q_goal_mouth_y.notna()
        tr = sh[on & ~sh.q_penalty]; y = tr.goal.astype(float).values; X = _xgot_X(tr)
        b = _logit_fit(X, y)
        out = pd.DataFrame({'on_target': on, 'xgot': 0.0}, index=sh.index)
        out.loc[on, 'xgot'] = _logit_pred(b, _xgot_X(sh[on]))
        fold = np.random.default_rng(seed).integers(0, folds, len(y)); cv = {}
        for k, Xk in (('pre-shot xG', X[:, :1]), ('xGOT', X)):
            p = np.zeros(len(y))
            for f in range(folds): p[fold == f] = _logit_pred(_logit_fit(Xk[fold != f], y[fold != f]), Xk[fold == f])
            cv[k] = dict(auc=_auc(y, p), logloss=-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        out.attrs['diag'] = dict(n=len(y), goals=int(y.sum()), cv=cv, coef=b)
        return out
    return _cached('xgot', D, run)


# ------------------------------------------------------------------ episodes (Q1)
def finishing_episodes(D):
    """One row per last-third episode = consecutive own-team touches in the finishing phase (x >= 66.7, open play,
    attacking-transition window excluded) inside one sequence. Computed for every team (league context).
    outcome: shot (an open-play shot inside the episode), set piece won (the next sequence is the team's own set piece:
    corner, final-third free kick, throw-in into the box), back to middle third, kept (stoppage), lost.
    box: a touch in the box or a completed pass into it during the episode."""
    def run():
        t, s = D['touches'], D['seqs']; ops = _open_play_shots(D)
        o = t[t.own & ~t.set_piece].copy()
        o['fin'] = o.phase == 'finishing'
        g = o.groupby('seq_id')
        o['ep_start'] = o.fin & ~g.fin.shift(1, fill_value=False)
        o['ep_id'] = np.where(o.fin, o.ep_start.cumsum(), -1)
        o['is_first'] = g.cumcount() == 0
        o['prev_phase'] = g.phase.shift(1)
        o['n_x'] = g.x.shift(-1)
        lok = (o.typeId == 1) & (o.outcome == 1)
        o['box'] = _in_box(o.x, o.y) | (lok & _in_box(o.q_end_x, o.q_end_y))
        o['z14'] = _in_zone14(o.x, o.y)
        o = o.join(ops[['xg', 'goal']])
        o['op_shot'] = o.xg.notna()
        b = o[o.fin]; gb = b.groupby('ep_id'); F = gb.head(1).set_index('ep_id'); L = gb.tail(1).set_index('ep_id')
        ep = pd.DataFrame({
            'seq_id': F.seq_id, 'poss_id': F.poss_id, 'match_id': F.match_id, 'mcode': F.mcode, 'grp': F.grp,
            'team': F.team, 'opp': F.opp, 'is_home': F.is_home, 'gd': F.gd, 'men_diff': F.men_diff,
            'minute': F.minute, 'clock': F.clock, 'periodId': F.periodId, 't_start': F.tsec, 't_last': L.tsec,
            'x_start': F.x, 'y_start': F.y, 'n_touch': gb.size(), 'n_pass': (b.typeId == 1).groupby(b.ep_id).sum(),
            'box': gb.box.any(), 'z14': gb.z14.any(), 'n_shots': gb.op_shot.sum(), 'xg': gb.xg.sum(),
            'goals': gb.goal.sum(),
            'last_player': L.playerName, 'last_type': L.typeId,
        })
        ep['dur'] = ep.t_last - ep.t_start
        ep['state'] = gc.state_label(ep.gd)
        seq_start = s.start_type.reindex(F.seq_id).values
        ep['start_kind'] = np.select(
            [F.is_first, F.prev_phase == 'att_transition', F.prev_phase == 'progression', F.prev_phase == 'build_up'],
            [seq_start, 'regain (after 10 s)', 'from middle third', 'from own third'], 'other')
        nxt = s[['team', 'grp', 'set_piece']].shift(-1)
        sp_won = ((nxt.team == s.team) & (nxt.grp == s.grp) & nxt.set_piece.fillna(False).astype(bool))
        end = s.end_type.reindex(L.seq_id).values
        is_last = (L.n_x.isna()).values
        ep['outcome'] = np.select(
            [ep.n_shots > 0, L.n_x.notna() & (L.n_x < gc.THIRD2),
             is_last & np.isin(end, ['turnover', 'stop_lost']),
             is_last & sp_won.reindex(L.seq_id).fillna(False).values],
            ['shot', 'back to middle third', 'lost', 'set piece won'], 'kept (stoppage)')
        return ep
    return _cached('episodes', D, run)


def outcome_mix(ep, by=None):
    if by is None: return (ep.outcome.value_counts(normalize=True) * 100).reindex(OUT_ORDER).fillna(0).round(1)
    g = ep.groupby(by, observed=True)
    m = g.outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUT_ORDER, fill_value=0) * 100
    return m.assign(box=g.box.mean() * 100, n=g.size()).round(1)


# ------------------------------------------------------------------ shots and how they were created (Q2, Q5)
def finishing_shots(D):
    """Open-play shots taken in the finishing phase, every team, with: how (action just before the shot, HOW_ORDER),
    the assisting player / pass origin for pass types, side (pass origin for crosses / cut-backs, else shot y),
    on_target, xgot, game state. opta_pull_back = the assisting pass carries Opta's own pull-back flag (q195)."""
    def run():
        t = D['touches']; ops = _open_play_shots(D)
        cols = ['team', 'typeId', 'outcome', 'playerId', 'playerName', 'x', 'y', 'q_end_x', 'q_end_y', 'q_cross',
                'q_through_ball', 'q_pull_back']
        p = t.groupby(['match_id', 'grp'])[cols].shift(1).add_prefix('a_')
        s = ops[ops.t_phase == 'finishing'].join(p)
        own = s.a_team == s.team
        pas = own & (s.a_typeId == 1) & (s.a_outcome == 1) & (s.a_playerId != s.playerId)
        crs = pas & s.a_q_cross.fillna(False).astype(bool)
        cut = pas & ~crs & ((s.a_q_pull_back.fillna(False).astype(bool))
                            | ((s.a_x >= CUTBACK_X) & ((s.a_y < 36.8) | (s.a_y > 63.2)) & (s.a_q_end_x < s.a_x)))
        s['how'] = np.select(
            [crs, cut, pas & s.a_q_through_ball.fillna(False).astype(bool), pas, own & (s.a_playerId == s.playerId)],
            HOW_ORDER[:5], 'rebound / loose ball')
        s['assist_player'] = s.a_playerName.where(pas)
        s['opta_pull_back'] = pas & s.a_q_pull_back.fillna(False).astype(bool)
        s['side'] = np.where(s.how.isin(['cross', 'cut-back']), _side(s.a_y), _side(s.y))
        s['state'] = gc.state_label(s.gd)
        return s.join(fit_xgot(D))
    return _cached('shots', D, run)


def _window_xg(ev, D):
    """Entries / crosses (columns seq_id, t_ev): open-play xG and shots in the same sequence within SHOT_WINDOW_S."""
    ops = _open_play_shots(D)[['t_seq_id', 't_tsec', 'xg', 'goal']].rename(columns={'t_seq_id': 'seq_id'})
    e = ev[['seq_id', 't_ev']].rename_axis('eid').reset_index()
    m = e.merge(ops, on='seq_id')
    m = m[(m.t_tsec >= m.t_ev) & (m.t_tsec <= m.t_ev + SHOT_WINDOW_S)]
    g = m.groupby('eid')
    return (g.xg.sum().reindex(ev.index).fillna(0), (g.size().reindex(ev.index).fillna(0) > 0),
            g.goal.sum().reindex(ev.index).fillna(0))


# ------------------------------------------------------------------ box entries (Q3) and crosses (Q4)
def box_entries(D):
    """Every team's open-play box entries in the finishing phase: completed passes (cross or other pass) from outside
    the box ending inside it, and carries from outside into the box. side / lane = where the action starts. xg10 /
    shot10 / goal10: open-play shots in the same sequence within 10 s (a shot can follow two entries)."""
    def run():
        t, c = D['touches'], D['carries']
        o = t[t.own & (t.phase == 'finishing')]
        rec = t[t.own].groupby('seq_id')[['playerName', 'role']].shift(-1).add_prefix('r_')
        p = o[(o.typeId == 1) & (o.outcome == 1) & ~_in_box(o.x, o.y) & _in_box(o.q_end_x, o.q_end_y)].join(rec)
        p = pd.DataFrame({'match_id': p.match_id, 'team': p.team, 'seq_id': p.seq_id, 't_ev': p.tsec,
                          'clock': p.clock, 'gd': p.gd, 'method': np.where(p.q_cross, 'cross', 'pass'),
                          'player': p.playerName, 'role': p.role, 'receiver': p.r_playerName,
                          'x0': p.x, 'y0': p.y, 'x1': p.q_end_x, 'y1': p.q_end_y})
        k = c[(c.phase == 'finishing') & ~_in_box(c.x, c.y) & _in_box(c.end_x, c.end_y)]
        k = pd.DataFrame({'match_id': k.match_id, 'team': k.team, 'seq_id': k.seq_id, 't_ev': k.tsec + k.dt,
                          'clock': k.clock, 'gd': k.gd, 'method': 'carry', 'player': k.playerName,
                          'role': t.role.reindex(k.index), 'receiver': None,
                          'x0': k.x, 'y0': k.y, 'x1': k.end_x, 'y1': k.end_y})
        be = pd.concat([p, k], ignore_index=True)
        be['lane'] = pd.Series(gc.lane(be.y0.values), index=be.index)
        be['side'] = be.lane.astype(str).map(SIDE_OF_LANE)
        be['xg10'], be['shot10'], be['goal10'] = _window_xg(be, D)
        return be
    return _cached('box_entries', D, run)


def crosses(D):
    """Every team's open-play crosses in the finishing phase (Opta cross flag, corners excluded): completed, receiver,
    side (y > 50 = left), and xG / shots within 10 s in the same sequence."""
    def run():
        t = D['touches']
        o = t[t.own & (t.phase == 'finishing') & (t.typeId == 1) & t.q_cross & ~t.q_corner]
        rec = t[t.own].groupby('seq_id').playerName.shift(-1)
        cr = pd.DataFrame({'match_id': o.match_id, 'team': o.team, 'seq_id': o.seq_id, 't_ev': o.tsec,
                           'clock': o.clock, 'player': o.playerName, 'role': o.role, 'completed': o.outcome == 1,
                           'receiver': rec.reindex(o.index).where(o.outcome == 1), 'x0': o.x, 'y0': o.y,
                           'x1': o.q_end_x, 'y1': o.q_end_y, 'side': np.where(o.y > 50, 'left', 'right')})
        cr['xg10'], cr['shot10'], cr['goal10'] = _window_xg(cr, D)
        return cr
    return _cached('crosses', D, run)


# ------------------------------------------------------------------ league context table
METRIC_LABELS = {
    'episodes_pm': 'Last-third episodes per match (open-play possession at x >= 66.7; set pieces and first 10 s after '
                   'a regain excluded)',
    'touches_pm': 'Own touches per match in last-third episodes',
    'passes_per_episode': 'Average passes per last-third episode',
    'sec_per_episode': 'Average seconds from first to last last-third action of an episode',
    'box_pct': '% of episodes reaching the box (touch in the box or completed pass into it)',
    'shot_pct': '% of episodes with an open-play shot (from anywhere in the final third, inside or outside the box)',
    'sp_won_pct': '% of episodes ending in a set piece won (corner, final-third free kick, throw-in into the box)',
    'back_pct': '% of episodes going back to the middle third (recycling)',
    'lost_pct': '% of episodes ending with the ball lost',
    'xg_per_100': 'Open-play xG (proxy) per 100 last-third episodes',
    'wing_touch_pct': '% of last-third touches in the two wing lanes',
    'zone14_touch_pct': '% of last-third touches in zone 14 (central third of the width, just outside the box)',
    'zone14_ep_pct': '% of last-third episodes with a touch in zone 14',
    'shots_pm': 'Open-play shots per match from last-third episodes',
    'xg_pm': 'Open-play xG (proxy) per match from last-third episodes',
    'goals_pm': 'Open-play goals per match from last-third episodes',
    'xg_per_shot': 'Average xG per shot (proxy)',
    'big_chance_pct': '% of shots flagged as a big chance by Opta',
    'on_target_pct': '% of shots on target (goals + saves; blocked shots are not on target)',
    'shots_in_box_pct': '% of open-play shots taken inside the box',
    'shots_outside_box_pct': '% of open-play shots taken outside the box',
    'shots_outside_box_pm': 'Open-play shots from outside the box per match',
    'xgot_pm': 'xGOT (post-shot xG) per match',
    'xgot_minus_xg_pm': 'xGOT minus xG per match: + = shots placed better than the chances suggest',
    'goals_minus_xgot_pm': 'Goals minus xGOT per match: + = scored more than the placement suggests (keepers beaten)',
    'box_entries_pm': 'Box entries per match (completed pass or carry from outside into the box)',
    'entry_pass_pm': 'Box entries per match by a completed pass (not a cross)',
    'entry_cross_pm': 'Box entries per match by a completed cross',
    'entry_carry_pm': 'Box entries per match by a carry',
    'entry_cross_share_pct': '% of box entries made by a completed cross',
    'entry_pass_share_pct': '% of box entries made by a completed pass (not a cross)',
    'entry_carry_share_pct': '% of box entries made by a carry',
    'entry_lwing_pct': '% of box entries starting in the left wing lane',
    'entry_lhs_pct': '% of box entries starting in the left half-space',
    'entry_rhs_pct': '% of box entries starting in the right half-space',
    'entry_rwing_pct': '% of box entries starting in the right wing lane',
    'entry_left_pct': '% of box entries starting on the left (left wing / left half-space)',
    'entry_centre_pct': '% of box entries starting in the centre lane',
    'entry_right_pct': '% of box entries starting on the right (right wing / right half-space)',
    'xg_per_entry': 'Open-play xG within 10 s per box entry',
    'crosses_pm': 'Open-play crosses per match (corners excluded)',
    'cross_cmp_pct': '% of open-play crosses completed',
    'cross_xg_per_100': 'Open-play xG within 10 s per 100 crosses',
    'crosses_left_pm': 'Open-play crosses per match from the left (y > 50)',
    'crosses_right_pm': 'Open-play crosses per match from the right (y < 50)',
    'rebound_xg_share_pct': '% of open-play xG from rebound / loose-ball shots',
    'takeon_pm': 'Take-ons (dribbles) per match in last-third episodes',
    'takeon_win_pct': '% of last-third take-ons won',
    'takeon_lwing_pm': 'Take-ons per match in the left wing lane of the last third',
    'takeon_rwing_pm': 'Take-ons per match in the right wing lane of the last third',
    'carry_share_lwing_pct': '% of box entries from the left wing lane made by a carry',
    'carry_share_rwing_pct': '% of box entries from the right wing lane made by a carry',
}
for _k in HOW_ORDER:
    METRIC_LABELS[f'how_{HOW_SLUG[_k]}_shots_pm'] = f'Shots per match created by: {_k}'
    METRIC_LABELS[f'how_{HOW_SLUG[_k]}_xg_pm'] = f'xG per match from shots created by: {_k}'


def team_table(ep, D):
    """League context table: one row per team."""
    g = ep.groupby('team'); nm = _matches_per_team(D).reindex(g.size().index)
    pct = lambda m: m.groupby(ep.team).mean() * 100
    out = pd.DataFrame({
        'episodes_pm': g.size() / nm, 'touches_pm': g.n_touch.sum() / nm, 'passes_per_episode': g.n_pass.mean(),
        'sec_per_episode': g.dur.mean(), 'box_pct': pct(ep.box), 'shot_pct': pct(ep.outcome == 'shot'),
        'sp_won_pct': pct(ep.outcome == 'set piece won'), 'back_pct': pct(ep.outcome == 'back to middle third'),
        'lost_pct': pct(ep.outcome == 'lost'), 'xg_per_100': g.xg.sum() / g.size() * 100,
    })
    t = D['touches']; o = t[t.own & (t.phase == 'finishing')]
    out['wing_touch_pct'] = (pd.Series(gc.lane(o.y), index=o.index).isin(['L wing', 'R wing'])
                             .groupby(o.team).mean() * 100)
    out['zone14_touch_pct'] = _in_zone14(o.x, o.y).groupby(o.team).mean() * 100
    out['zone14_ep_pct'] = pct(ep.z14)
    fs = finishing_shots(D); gs = fs.groupby('team')
    out['shots_pm'] = gs.size() / nm; out['xg_pm'] = gs.xg.sum() / nm; out['goals_pm'] = gs.goal.sum() / nm
    out['xg_per_shot'] = gs.xg.mean(); out['big_chance_pct'] = gs.q_big_chance.mean() * 100
    out['shots_in_box_pct'] = _in_box(fs.x, fs.y).groupby(fs.team).mean() * 100
    out['shots_outside_box_pct'] = 100 - out.shots_in_box_pct
    out['shots_outside_box_pm'] = (~_in_box(fs.x, fs.y)).groupby(fs.team).sum() / nm
    out['on_target_pct'] = gs.on_target.mean() * 100; out['xgot_pm'] = gs.xgot.sum() / nm
    out['xgot_minus_xg_pm'] = out.xgot_pm - out.xg_pm; out['goals_minus_xgot_pm'] = out.goals_pm - out.xgot_pm
    be = box_entries(D); m = pd.crosstab(be.team, be.method).reindex(columns=METHOD_ORDER, fill_value=0)
    out['box_entries_pm'] = m.sum(1) / nm
    for k in METHOD_ORDER: out[f'entry_{k}_pm'] = m[k] / nm
    out['entry_cross_share_pct'] = m.cross / m.sum(1) * 100
    sd = pd.crosstab(be.team, be.side, normalize='index') * 100
    for k in SIDES: out[f'entry_{k}_pct'] = sd.get(k, 0)
    ln = pd.crosstab(be.team, be.lane.astype(str), normalize='index') * 100
    for lane_, slug in LANE_SLUG.items():
        if slug != 'centre': out[f'entry_{slug}_pct'] = ln.get(lane_, 0)      # centre lane = entry_centre_pct
    for k in ('pass', 'carry'): out[f'entry_{k}_share_pct'] = m[k] / m.sum(1) * 100
    out['xg_per_entry'] = be.groupby('team').xg10.mean()
    cr = crosses(D); gc_ = cr.groupby('team')
    out['crosses_pm'] = gc_.size() / nm; out['cross_cmp_pct'] = gc_.completed.mean() * 100
    out['cross_xg_per_100'] = gc_.xg10.mean() * 100
    for k in ('left', 'right'):
        out[f'crosses_{k}_pm'] = cr[cr.side == k].groupby('team').size().reindex(out.index).fillna(0) / nm
    hs = fs.groupby(['team', 'how']).agg(n=('xg', 'size'), xg=('xg', 'sum'))
    for k in HOW_ORDER:
        sub = hs.xs(k, level='how') if k in hs.index.get_level_values('how') else pd.DataFrame(columns=['n', 'xg'])
        out[f'how_{HOW_SLUG[k]}_shots_pm'] = sub.n.reindex(out.index).fillna(0) / nm
        out[f'how_{HOW_SLUG[k]}_xg_pm'] = sub.xg.reindex(out.index).fillna(0) / nm
    out['rebound_xg_share_pct'] = out.how_rebound_xg_pm / out.xg_pm * 100
    to = o[o.typeId == 3]                                      # take-ons (Opta type 3) in the finishing phase
    out['takeon_pm'] = to.groupby('team').size().reindex(out.index).fillna(0) / nm
    out['takeon_win_pct'] = to.groupby('team').outcome.mean() * 100
    to_lane = pd.Series(gc.lane(to.y), index=to.index).astype(str)
    lane_e = be.lane.astype(str)
    for lane_, slug in (('L wing', 'lwing'), ('R wing', 'rwing')):        # 1-v-1 threat on each flank
        out[f'takeon_{slug}_pm'] = to[to_lane == lane_].groupby('team').size().reindex(out.index).fillna(0) / nm
        x = be[lane_e == lane_]
        out[f'carry_share_{slug}_pct'] = (x.method == 'carry').groupby(x.team).mean() * 100
    return out.astype(float)


def with_rank(tab, team):
    out = bu.with_rank(tab, team, labels=METRIC_LABELS)
    for c in ('goals_pm', 'goals_minus_xgot_pm'):          # small per-match values: 2 decimals like xG
        if c in out.index: out.loc[c, ['team', 'league_avg']] = [round(tab.at[team, c], 2), round(tab[c].mean(), 2)]
    return out


# report table colouring (gr._table): +1 higher is better, -1 lower is better, 0 = style. setdefault keeps the
# meaning of codes shared with other chapters (lost_pct, back_pct, xg_per_100, entry_*_pct ...).
METRIC_DIRECTION = {
    'box_pct': 1, 'shot_pct': 1, 'sp_won_pct': 1, 'wing_touch_pct': 0, 'zone14_touch_pct': 0, 'zone14_ep_pct': 0,
    'shots_pm': 1, 'xg_pm': 1, 'goals_pm': 1,
    'xg_per_shot': 1, 'big_chance_pct': 1, 'on_target_pct': 1, 'xgot_pm': 1, 'xgot_minus_xg_pm': 1,
    'shots_in_box_pct': 0, 'shots_outside_box_pct': 0, 'shots_outside_box_pm': 0,
    'goals_minus_xgot_pm': 1, 'box_entries_pm': 1, 'entry_pass_pm': 0, 'entry_cross_pm': 0, 'entry_carry_pm': 0,
    'entry_cross_share_pct': 0, 'entry_pass_share_pct': 0, 'entry_carry_share_pct': 0, 'entry_lwing_pct': 0,
    'entry_lhs_pct': 0, 'entry_rhs_pct': 0, 'entry_rwing_pct': 0, 'xg_per_entry': 1, 'crosses_pm': 0,
    'cross_cmp_pct': 1, 'cross_xg_per_100': 1, 'crosses_left_pm': 0, 'crosses_right_pm': 0,
    'rebound_xg_share_pct': 0, 'takeon_pm': 0, 'takeon_win_pct': 1, 'takeon_lwing_pm': 0, 'takeon_rwing_pm': 0,
    'carry_share_lwing_pct': 0, 'carry_share_rwing_pct': 0,
    **{f'how_{s}_shots_pm': 0 for s in HOW_SLUG.values()}, **{f'how_{s}_xg_pm': 1 for s in HOW_SLUG.values()},
}


def _register_directions():
    from fmptool.gamemodel import report as gr
    for k, v in METRIC_DIRECTION.items(): gr.METRIC_DIRECTION.setdefault(k, v)


_register_directions()


def creation_table(D, team):
    """Shot creation for the team vs the league average team: shots and xG per match, xG per shot, goals, rank."""
    fs = finishing_shots(D); nm = _matches_per_team(D); me = fs[fs.team == team]
    k = fs.groupby(['team', 'how']).agg(n=('xg', 'size'), xg=('xg', 'sum')).unstack('how', fill_value=0)
    xs = k['xg'].div(nm, axis=0).reindex(columns=HOW_ORDER, fill_value=0)
    ns = k['n'].div(nm, axis=0).reindex(columns=HOW_ORDER, fill_value=0)
    lg = fs.groupby('how').xg.agg(['sum', 'size']).reindex(HOW_ORDER)
    mg = me.groupby('how').agg(n=('xg', 'size'), xg=('xg', 'sum'), goals=('goal', 'sum')).reindex(HOW_ORDER).fillna(0)
    out = pd.DataFrame({
        'shots_pm': ns.loc[team], 'league_shots_pm': ns.mean(), 'xg_pm': xs.loc[team], 'league_xg_pm': xs.mean(),
        'xg_per_shot': mg.xg / mg.n.replace(0, np.nan), 'league_xg_per_shot': lg['sum'] / lg['size'],
        'shots': mg.n, 'goals': mg.goals, 'rank_xg_pm': xs.rank(ascending=False, method='min').loc[team],
    })
    out.index.name = 'created by'
    return out.round(3)


def lane_method_table(D):
    """Every team's box entries by starting lane x method: entries and open-play xG within 10 s per entry."""
    be = box_entries(D)
    return (be.assign(lane=be.lane.astype(str)).groupby(['team', 'lane', 'method']).xg10
            .agg(entries='size', xg_per_entry='mean'))


def best_entries(D, team, top=3):
    """The team's lane x method combinations with the most xG within 10 s per entry (>= BEST_MIN_ENTRIES entries),
    each with its league rank and team average among the teams with >= BEST_MIN_LEAGUE entries of that kind."""
    lm = lane_method_table(D); me = lm.xs(team, level='team')
    me = me[me.entries >= BEST_MIN_ENTRIES].sort_values('xg_per_entry', ascending=False).head(top)
    rows = []
    for (lane_, meth), r in me.iterrows():
        s = lm.xs((lane_, meth), level=('lane', 'method'))
        s = s[s.entries >= BEST_MIN_LEAGUE].xg_per_entry
        rk = int(s.rank(ascending=False, method='min')[team])
        rows.append(dict(lane=lane_, method=meth, label=f'{LANE_NAME[lane_]} {meth}', entries=int(r.entries),
                         xg_per_entry=r.xg_per_entry, rank=rk, n_teams=len(s), league_avg=s.mean(), series=s))
    return rows


TOP_SOURCE_MIN_SHOTS = 5    # xG per shot by source: team needs >= 5 shots of that kind; league = teams with >= 5 too


def top_sources(D, team, by='xg_pm', top=3, min_shots=TOP_SOURCE_MIN_SHOTS):
    """The team's biggest shot-creation sources: by='xg_pm' (xG per match, all sources, league = all 20 teams) or
    'xg_per_shot' (sources with >= min_shots team shots, league = teams with >= min_shots such shots). Each row: how,
    value, rank, n_teams, league_avg (mean of the teams compared), shots."""
    fs = finishing_shots(D); nm = _matches_per_team(D)
    k = fs.groupby(['team', 'how']).agg(n=('xg', 'size'), xg=('xg', 'sum'), xps=('xg', 'mean'))
    rows = []
    for h in HOW_ORDER:
        s = k.xs(h, level='how') if h in k.index.get_level_values('how') else None
        if s is None: continue
        if by == 'xg_pm':
            v = (s.xg / nm).reindex(nm.index).fillna(0)
        else:
            s = s[s.n >= min_shots]
            if team not in s.index: continue
            v = s.xps
        rows.append(dict(how=h, value=float(v[team]), rank=int(v.rank(ascending=False, method='min')[team]),
                         n_teams=len(v), league_avg=float(v.mean()), shots=int(k.n.get((team, h), 0)), series=v))
    return sorted(rows, key=lambda r: -r['value'])[:top]


def side_table(D, team):
    """Box entries by side x method: team entries (total, per match, share), xG within 10 s per entry, league xG per
    entry for the same method and side."""
    be = box_entries(D); nm = _matches_per_team(D)[team]; me = be[be.team == team]
    g = me.groupby(['side', 'method']).agg(entries=('xg10', 'size'), xg_per_entry=('xg10', 'mean'),
                                           shot_pct=('shot10', 'mean'))
    lg = be.groupby(['side', 'method']).agg(league_xg_per_entry=('xg10', 'mean'))
    out = g.join(lg)
    out.insert(1, 'per_match', out.entries / nm)
    out.insert(2, 'share_pct', out.entries / len(me) * 100)
    out['shot_pct'] *= 100
    idx = pd.MultiIndex.from_product([SIDES, METHOD_ORDER], names=['side', 'method'])
    return out.reindex(idx).dropna(how='all').round(3)


def _side_display(D, team):
    """side_table for the report: xG per 100 entries (one decimal) instead of per entry."""
    s = side_table(D, team)
    return pd.DataFrame({'entries': s.entries, 'per_match': s.per_match.round(1), 'share_pct': s.share_pct.round(1),
                         'shot_pct': s.shot_pct.round(1), 'xg_per_100_entries': (s.xg_per_entry * 100).round(1),
                         'league_xg_per_100_entries': (s.league_xg_per_entry * 100).round(1)})


# ------------------------------------------------------------------ players (Q7)
def _minutes(D, team):
    seg = D['segments']; return seg[seg.team == team].groupby('player').sec.sum() / 60


def shooters(D, team, min_minutes=270):
    """Per player: shots, on target, xG, xGOT, goals (open play, finishing phase), totals and per 90."""
    fs = finishing_shots(D); me = fs[fs.team == team]; g = me.groupby('playerName')
    out = pd.DataFrame({'minutes': _minutes(D, team)})
    out['shots'] = g.size(); out['on_target'] = g.on_target.sum(); out['xg'] = g.xg.sum()
    out['xgot'] = g.xgot.sum(); out['goals'] = g.goal.sum()
    out = out.fillna(0)
    for k in ('shots', 'xg', 'xgot', 'goals'): out[f'{k}_p90'] = out[k] / out.minutes.clip(lower=1) * 90
    out['xg_per_shot'] = out.xg / out.shots.replace(0, np.nan)
    out['role'] = pg._main_role(D, team); out.index.name = 'player'
    out = out[(out.minutes >= min_minutes) & (out.shots > 0)].sort_values('xg_p90', ascending=False)
    out['minutes'] = out.minutes.round()
    return out[['role', 'minutes', 'shots', 'on_target', 'xg', 'xgot', 'goals', 'shots_p90', 'xg_p90', 'xgot_p90',
                'goals_p90', 'xg_per_shot']].round(2)


def creators(D, team, min_minutes=270):
    """Per player: shot assists (pass just before a shot) and their xG (xA proxy), box entries (pass / cross / carry),
    completed crosses; totals and per 90."""
    fs = finishing_shots(D); me = fs[(fs.team == team) & fs.assist_player.notna()]
    be = box_entries(D); be = be[be.team == team]; cr = crosses(D); cr = cr[cr.team == team]
    out = pd.DataFrame({'minutes': _minutes(D, team)})
    out['shot_assists'] = me.assist_player.value_counts(); out['xa'] = me.groupby('assist_player').xg.sum()
    out['box_entries'] = be.player.value_counts(); out['crosses_completed'] = cr[cr.completed].player.value_counts()
    out = out.fillna(0)
    for k in ('shot_assists', 'xa', 'box_entries'): out[f'{k}_p90'] = out[k] / out.minutes.clip(lower=1) * 90
    out['role'] = pg._main_role(D, team); out.index.name = 'player'
    out = out[(out.minutes >= min_minutes) & ((out.shot_assists > 0) | (out.box_entries > 0))]
    out = out.sort_values('xa_p90', ascending=False); out['minutes'] = out.minutes.round()
    return out[['role', 'minutes', 'shot_assists', 'xa', 'box_entries', 'crosses_completed', 'shot_assists_p90',
                'xa_p90', 'box_entries_p90']].round(2)


# ------------------------------------------------------------------ plotly figures
_layout = pg._layout


def _labels(D, team, x):
    return gc.match_labels(D['matches'], team).reindex(x.match_id).values


def _final_third(fig, height=560, labels=True, y=(-3, 103)):
    """Zoom a full plotly_pitch to the final third (keep the lane-label margin only when the figure has labels)."""
    fig.update_layout(height=height, xaxis=dict(range=[gc.THIRD2 - 4, 123 if labels else 103]),
                      yaxis=dict(range=list(y)))
    return fig


BOX_RANGE_CORNERS = {'br': 'Box-first', 'tr': 'Box and range', 'tl': 'Range-first', 'bl': 'Patient, rarely in'}


def fig_box_vs_shot(ep, D, team, logos=None):
    """League scatter: % of last-third episodes reaching the box vs % of open-play shots taken outside the box, with
    the four corners labelled (BOX_RANGE_CORNERS; corners are relative to the league averages)."""
    return _corner_pills(_box_vs_range(ep, D, team, logos), BOX_RANGE_CORNERS)


def _corner_pills(fig, corners):
    """Corner labels of a pg._league_scatter in the profile-map style (gd.fig_profile_map: bold white capitals on
    gd.QUADRANT_COLORS). corners: {'tr'|'tl'|'br'|'bl': label}, relative to the dashed league-average lines."""
    from fmptool.common import display as gd
    # room for the pills above / below the teams; logos are sized in data units, so stretch their height to match
    yr = list(fig.layout.yaxis.range); span = yr[1] - yr[0]; pad = .1 * span
    fig.update_yaxes(range=[yr[0] - pad, yr[1] + pad])
    k_ = (span + 2 * pad) / span
    fig.layout.images = tuple(im.update(sizey=im.sizey * k_) for im in fig.layout.images)
    for k, txt in corners.items():
        fig.add_annotation(text=f'<b>{txt.upper()}</b>', xref='x domain', yref='y domain', showarrow=False,
                           x=0.005 if k[1] == 'l' else 0.995, y=0.99 if k[0] == 't' else 0.01,
                           xanchor='left' if k[1] == 'l' else 'right', yanchor='top' if k[0] == 't' else 'bottom',
                           font=dict(size=11, color='white'), bgcolor=gd.QUADRANT_COLORS[k], borderpad=5)
    return fig


def _corner(tab, team, x, y):
    """'tr' / 'tl' / 'br' / 'bl': the team's corner relative to the league averages of x and y."""
    return ('t' if tab.at[team, y] >= tab[y].mean() else 'b') + ('r' if tab.at[team, x] >= tab[x].mean() else 'l')


def _box_vs_range(ep, D, team, logos=None):
    return pg._league_scatter(team_table(ep, D), team, 'box_pct', 'shots_outside_box_pct',
                              '% of last-third episodes reaching the box', '% of open-play shots from outside the box',
                              gc.titled('Getting into the box vs shooting from range (one point per team)')
                              + '<br><sup>box reached = a touch in the box or a completed pass into it · shots = '
                                'open-play shots from last-third episodes · partly linked by construction: episodes '
                                'that reach the box end in box shots more often · dashed lines = league '
                                'averages</sup>',
                              logos=logos)


def fig_finishing_touches(D, team):
    """Zone map: share of the team's last-third (finishing-phase) touches per zone x lane."""
    from fmptool.common import plotting as gp
    t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'finishing')]
    lane_sh = pd.Series(gc.lane(o.y)).value_counts(normalize=True) * 100
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: where last-third touches happen (share of {len(o)} touches)'),
        lanes=True, lane_labels={ln: f'<b>{lane_sh.get(ln, 0):.0f}%</b>' for ln in gc.LANES})
    fig = gp.add_zone_heatmap(fig, o.x, o.y, np.array([gc.THIRD2, 83, 94.2, 100]),
                              np.array(gc.LANE_EDGES[:-1] + [100.0]))
    return _final_third(fig)


def fig_outcomes_by_state(ep, team):
    """Stacked 100% bars: last-third episode outcomes by game state, with the box-reached share in the label."""
    import plotly.graph_objects as go
    m = outcome_mix(ep[ep.team == team], 'state').reindex(STATES).dropna(subset=['n'])
    lab = [f'{i} (n={int(r.n)}, box {r.box:.0f}%)' for i, r in m.iterrows()]
    fig = go.Figure()
    for k in OUT_ORDER:
        fig.add_bar(y=lab, x=m[k], name=k, orientation='h',
                    marker=dict(color=OUT_COL[k], line=dict(color=C['surface'], width=2)),
                    hovertemplate=k + ': %{x:.1f}%<extra></extra>')
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: how last-third episodes end, by game state (% of '
                                  'episodes)'), height=380, barmode='stack',
                   xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.2, traceorder='normal'))


def fig_outcomes_league(ep, team):
    """Stacked 100% bars: last-third episode outcomes for every team, sorted by the shot share."""
    import plotly.graph_objects as go
    m = outcome_mix(ep, 'team').sort_values('shot')
    lab = [f'<b>{gc.display_name(i)}</b>' if i == team else gc.display_name(i) for i in m.index]
    fig = go.Figure()
    for k in OUT_ORDER:
        fig.add_bar(y=lab, x=m[k], name=k, orientation='h',
                    marker=dict(color=OUT_COL[k], line=dict(color=C['surface'], width=1)),
                    hovertemplate='%{y}<br>' + k + ': %{x:.1f}%<extra></extra>')
    return _layout(fig, gc.titled('How last-third episodes end, every team (% of episodes, sorted by shot share)'),
                   height=660, barmode='stack', xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.08, traceorder='normal'))


def fig_creation(D, team):
    """Grouped bars: xG per match by how the shot was created, team vs league average team (hover: shots, xG/shot)."""
    import plotly.graph_objects as go
    ct = creation_table(D, team).iloc[::-1]; name = gc.display_name(team)
    fig = go.Figure()
    fig.add_bar(y=ct.index, x=ct.league_xg_pm, name='league average team', orientation='h', marker_color=C['grey'],
                customdata=np.c_[ct.league_shots_pm, ct.league_xg_per_shot],
                hovertemplate='%{y}<br>league: %{x:.2f} xG per match<br>%{customdata[0]:.2f} shots per match, '
                              '%{customdata[1]:.3f} xG per shot<extra></extra>')
    fig.add_bar(y=ct.index, x=ct.xg_pm, name=name, orientation='h', marker_color=C['blue'],
                customdata=np.c_[ct.shots_pm, ct.xg_per_shot.fillna(0), ct.shots, ct.goals, ct.rank_xg_pm],
                hovertemplate='%{y}<br>' + name + ': %{x:.2f} xG per match (rank %{customdata[4]:.0f})<br>'
                              '%{customdata[0]:.2f} shots per match, %{customdata[1]:.3f} xG per shot<br>'
                              '%{customdata[2]:.0f} shots, %{customdata[3]:.0f} goals<extra></extra>')
    return _layout(fig, gc.titled(f'{name}: how open-play chances are created (xG per match by the action before the '
                                  'shot)') + '<br><sup>hover a bar for shots per match and xG per shot</sup>',
                   height=420, barmode='group', xaxis=dict(title='xG per match', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.18, traceorder='reversed'))


GOAL_SEQ_S = 20.0           # goal replay: at most the last 20 s of the possession sequence before the goal


def goal_sequences(D, team, max_s=GOAL_SEQ_S):
    """For every open-play goal of `team` from a last-third episode: the on-ball actions of its possession sequence
    (both teams; opponent touches flipped into the team's frame) and the derived carries in between, up to the goal,
    at most the last `max_s` seconds. Same format as bu.loss_sequences, so the click script draws it the same way:
    {shot index (str): dict(title, actions)}, action = dict(k=pass|carry|shot|other, side=team|opp, x0, y0, x1, y1, ok,
    txt)."""
    t, c, sh = D['touches'], D['carries'], D['shots']
    fs = finishing_shots(D); g = fs[(fs.team == team) & fs.goal]
    lab = gc.match_labels(D['matches'], team)
    out = {}
    for ix, r in g.iterrows():
        sid = t.at[ix, 'seq_id']; t_goal = t.at[ix, 'tsec']
        w = t[(t.seq_id == sid) & (t.tsec >= t_goal - max_s)].sort_index()
        w = w[w.index <= ix]
        cut = len(t[(t.seq_id == sid) & (t.index <= ix)]) > len(w)
        cw = c[(c.seq_id == sid) & (c.tsec >= w.tsec.min()) & (c.tsec < t_goal)]
        flip = lambda side, *v: [None if pd.isna(a) else round(float(100 - a if side == 'opp' else a), 1) for a in v]
        rows = []
        for j, e in w.iterrows():
            side = 'team' if e.team == team else 'opp'
            if e.typeId in (1, 2):
                x0, y0, x1, y1 = flip(side, e.x, e.y, e.q_end_x, e.q_end_y)
                kind, ok = 'pass', bool(e.outcome == 1)
                txt = f'{e.playerName} pass' + ('' if ok else ' (not completed)')
            elif e.typeId in bu.SHOT_TYPES:
                x0, y0 = flip(side, e.x, e.y); x1 = y1 = None; kind, ok = 'shot', True
                xg = sh.xg.get(j, np.nan); gl = bool(sh.goal.get(j, False))
                txt = f'{e.playerName} shot, xG {xg:.2f}' + (' - GOAL' if gl else '')
            else:
                x0, y0 = flip(side, e.x, e.y); x1 = y1 = None; kind, ok = 'other', bool(e.outcome == 1)
                txt = f'{e.playerName} {bu.ACTION_NAMES.get(e.typeId, "action")}'
            rows.append((e.tsec, dict(k=kind, side=side, x0=x0, y0=y0, x1=x1, y1=y1, ok=ok, txt=f'{e.clock} {txt}')))
        acts = [a for _, a in rows]
        for _, cr in cw.sort_values('tsec', ascending=False).iterrows():   # carry right after the action it starts at
            side = 'team' if cr.team == team else 'opp'
            x0, y0, x1, y1 = flip(side, cr.x, cr.y, cr.end_x, cr.end_y)
            pos = sum(1 for ts, _ in rows if ts <= cr.tsec + 1e-6)
            acts.insert(pos, dict(k='carry', side=side, x0=x0, y0=y0, x1=x1, y1=y1, ok=True,
                                  txt=f'{cr.clock} {cr.playerName} carry {cr.dist:.0f} m'))
        out[str(ix)] = dict(
            title=f'{lab.get(r.match_id, "")} · {r.clock} · GOAL {r.playerName}'
                  + (f' (from {r.assist_player})' if isinstance(r.assist_player, str) else '')
                  + f' · {r.how} · xG {r.xg:.2f}, xGOT {r.xgot:.2f} · '
                  + (f'last {max_s:.0f} s of the sequence' if cut else 'whole sequence'),
            actions=acts)
    return out


# click script for the shot map: bu / gp loss replay, pointed at the team's own goal (x = 100), plus a 'Goals only'
# checkbox above the pitch that hides the traces listed in layout.meta['nongoal']. Registered in gp.SCRIPTS at
# import.
def _goal_js():
    from fmptool.common import plotting as gp
    js = gp.LOSS_SEQUENCES_JS
    R = [("x:[a.x0, 0], y:[a.y0, 50]", "x:[a.x0, 100], y:[a.y0, 50]"),
         ("""    box.innerHTML = 'Click a yellow / red dot to replay the sequence from the loss to the shot '
      + '(arrow = pass, dotted line = carry, star = shot).';""",
          """    box.innerHTML = 'Click a goal (large star) to replay the sequence that led to it '
      + '(arrow = pass, dotted line = carry, star = shot; grey = not completed, black = opponent).';"""),
         ("  gd.parentNode.insertBefore(box, gd.nextSibling);\n",
          """  gd.parentNode.insertBefore(box, gd.nextSibling);
  if (M.nongoal && M.nongoal.length){               // 'Goals only': hide the non-goal shot traces
    var cbx = document.createElement('label');
    cbx.style.cssText = 'font-size:12px;color:#0b0b0b;margin:2px 0 4px 8px;display:inline-flex;gap:6px;'
      + 'align-items:center;cursor:pointer;user-select:none';
    cbx.innerHTML = '<input type="checkbox" style="margin:0"> Goals only';
    gd.parentNode.insertBefore(cbx, gd);            // above the pitch: visible without scrolling the plot
    cbx.querySelector('input').addEventListener('change', function(ev){
      Plotly.restyle(gd, {visible: ev.target.checked ? false : true}, M.nongoal);
    });
  }
""")]
    for a, b in R:
        assert js.count(a) == 1, f'goal replay: {a[:40]!r} not found once in gp.LOSS_SEQUENCES_JS (plotting changed?)'
        js = js.replace(a, b)
    return js


GOALS_ONLY_JS = r"""
(function(){
  // 'Goals only' checkbox above the plot: hides the traces listed in layout.meta['nongoal'] (no relayout)
  var gd = document.getElementById('{plot_id}'); var M = gd.layout.meta || {};
  if (!M.nongoal || !M.nongoal.length) return;
  var cbx = document.createElement('label');
  cbx.style.cssText = 'font-size:12px;color:#0b0b0b;margin:2px 0 4px 8px;display:inline-flex;gap:6px;'
    + 'align-items:center;cursor:pointer;user-select:none';
  cbx.innerHTML = '<input type="checkbox" style="margin:0"> Goals only';
  gd.parentNode.insertBefore(cbx, gd);
  cbx.querySelector('input').addEventListener('change', function(ev){
    Plotly.restyle(gd, {visible: ev.target.checked ? false : true}, M.nongoal);
  });
})();
"""


def _register_scripts():
    from fmptool.common import plotting as gp
    gp.SCRIPTS['goals_only'] = GOALS_ONLY_JS
    gp.SCRIPTS['goal_sequences'] = _goal_js()        # assignment, so a module reload updates it


_register_scripts()


def fig_shot_map(D, team):
    """Open-play shots from last-third episodes on the pitch: colour = how the chance was created, size = xG,
    star = goal. Hover: match, clock, shooter, assister, xG, xGOT. Above the pitch: a 'Goals only' checkbox; a click
    on a goal replays the sequence that led to it (goal_sequences; clear with '✕ clear', a second click, double-click
    or Esc). In Jupyter show it with gp.show(fig); the report attaches the script itself."""
    import plotly.graph_objects as go
    from fmptool.common import plotting as gp
    fs = finishing_shots(D); x = fs[fs.team == team]; lab = _labels(D, team, x)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: open-play shots from settled attacks (n={len(x)}, '
                        f'{x.xg.sum():.1f} xG, {int(x.goal.sum())} goals)')
        + '<br><sup>colour = action before the shot · size = xG · star = goal · click a goal to replay the sequence '
          '· click a legend item to hide it</sup>')
    hv = [f'{m} · {c}<br>{p}' + (f' (from {a})' if isinstance(a, str) else '') + f'<br>{h} · xG {g:.2f} · xGOT '
          f'{o:.2f}' + (' · <b>goal</b> - click to replay the sequence' if gl else '') for m, c, p, a, h, g, o, gl in
          zip(lab, x.clock, x.playerName, x.assist_player, x.how, x.xg, x.xgot, x.goal)]
    x = x.assign(_h=hv); nongoal = []
    for k in HOW_ORDER:
        s = x[x.how == k]
        if s.empty: continue
        for gl in (False, True):                       # one trace per kind and outcome; goals on top, clickable
            q = s[s.goal == gl]
            if q.empty: continue
            fig.add_trace(go.Scatter(
                x=q.x, y=q.y, mode='markers', name=f'{k} ({len(s)})', legendgroup=k,
                showlegend=bool(not gl or s.goal.all()), text=q._h, hovertemplate='%{text}<extra></extra>',
                customdata=[str(i) for i in q.index] if gl else None,
                marker=dict(size=(8 + 45 * q.xg).tolist() if not gl else (14 + 45 * q.xg).tolist(), color=HOW_COL[k],
                            opacity=.85 if not gl else 1, symbol='star' if gl else 'circle',
                            line=dict(color=C['ink'], width=1.2 if gl else .5))))
            if not gl: nongoal.append(len(fig.data) - 1)
    fig.update_layout(meta=dict(gm_js=['goal_sequences'], seqs=goal_sequences(D, team), nongoal=nongoal,
                                colors=dict(team=C['blue'], opp=C['ink'], shot=C['yellow'], goal=C['red'])))
    # whole pitch (no lane-label margin): goal sequences often start in the own half, and the click script must not
    # relayout (it would drop its handlers), so the view has to hold the longest replay from the start
    return fig.update_layout(height=640, xaxis=dict(range=[-3, 104]), yaxis=dict(range=[-3, 103]))


def fig_box_entry_map(D, team):
    """Box entries (from -> to) by method; lane labels = team share of entries starting in that lane, and league."""
    from fmptool.common import plotting as gp
    be = box_entries(D); x = be[be.team == team]; lab = _labels(D, team, x)
    tl = x.lane.value_counts(normalize=True) * 100; ll = be.lane.value_counts(normalize=True) * 100
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: box entries by method and lane (n={len(x)})')
        + '<br><sup>lane label = team share of entries starting there and league share · hover an end point for '
          'match, clock and xG within 10 s</sup>',
        lanes=True, lane_labels={ln: f'<b>{tl.get(ln, 0):.0f}%</b><br>league {ll.get(ln, 0):.0f}%' for ln in gc.LANES})
    for k in METHOD_ORDER:
        s = x[x.method == k]; lb = lab[(x.method == k).values]
        hv = [f'{m} · {c}<br>{p}' + (f' → {r}' if isinstance(r, str) else '') + f'<br>{k} · xG within 10 s {g:.2f}'
              for m, c, p, r, g in zip(lb, s.clock, s.player, s.receiver, s.xg10)]
        gp.add_segments(fig, s.x0, s.y0, s.x1, s.y1, METHOD_COL[k], f'{k} {len(s) / max(len(x), 1) * 100:.0f}%', hv)
    return _final_third(fig, 600)


def fig_side_xg(D, team):
    """Bars: xG within 10 s per box entry by side and method, team (bars, n in label) vs league (diamonds)."""
    import plotly.graph_objects as go
    st = side_table(D, team).reset_index(); name = gc.display_name(team)
    fig = go.Figure()
    for k in METHOD_ORDER:
        s = st[st.method == k]
        fig.add_bar(x=s.side, y=s.xg_per_entry, name=f'{name}: {k}', marker_color=METHOD_COL[k],
                    text=[f'n={int(n)}' for n in s.entries], textposition='outside', offsetgroup=k,
                    customdata=np.c_[s.entries, s.shot_pct],
                    hovertemplate='%{x} · ' + k + '<br>xG within 10 s per entry: %{y:.3f}<br>%{customdata[0]:.0f} '
                                  'entries, %{customdata[1]:.0f}% followed by a shot<extra></extra>')
        fig.add_scatter(x=s.side, y=s.league_xg_per_entry, mode='markers', name=f'league: {k}', offsetgroup=k,
                        marker=dict(symbol='diamond', size=11, color=C['ink'], line=dict(color=C['surface'], width=1)),
                        hovertemplate='%{x} · ' + k + '<br>league: %{y:.3f} xG per entry<extra></extra>',
                        showlegend=k == METHOD_ORDER[0], legendgroup='league')
    fig.data[1].name = 'league average (same side and method)'
    return _layout(fig, gc.titled(f'{name}: what box entries produce, by side and method (open-play xG within 10 s '
                                  'per entry)') + '<br><sup>diamond = league average for the same side and method · '
                                                  'small n: read differences of a few hundredths as noise</sup>',
                   height=440, barmode='group', scattermode='group', yaxis=dict(title='xG per entry',
                                                                                 gridcolor=C['grid']),
                   xaxis=dict(categoryorder='array', categoryarray=SIDES), legend=dict(orientation='h', y=-0.2))


def cross_goals(D, team):
    """Open-play goals that follow a cross of `team`: same sequence, within SHOT_WINDOW_S of the cross (the same window
    as 'xG within 10 s'). Each goal is credited to the LAST cross before it only (one cross per goal, even when an
    earlier cross in the window was cleared and crossed in again). One row per goal: cross index cid, shot index sid,
    shot x / y / xg, shooter, clock."""
    cr = crosses(D); x = cr[cr.team == team]
    ops = _open_play_shots(D); g = ops[ops.goal & (ops.team == team)]
    m = (x[['seq_id', 't_ev']].rename_axis('cid').reset_index()
         .merge(g[['t_seq_id', 't_tsec', 'x', 'y', 'xg', 'playerName', 'clock', 'match_id']].rename_axis('sid')
                .reset_index(), left_on='seq_id', right_on='t_seq_id'))
    m = m[(m.t_tsec >= m.t_ev) & (m.t_tsec <= m.t_ev + SHOT_WINDOW_S)]
    return m.sort_values('t_ev').drop_duplicates('sid', keep='last')         # last cross before each goal


def fig_cross_map(D, team):
    """Open-play crosses (from -> to): not completed = grey, completed = orange, last cross before a goal within 10 s =
    red, with the goal shot as a red star (size = xG). A 'Goals only' checkbox above the pitch hides the other crosses
    (click script 'goals_only'; in Jupyter show it with gp.show(fig), the report attaches the script itself)."""
    import plotly.graph_objects as go
    from fmptool.common import plotting as gp
    cr = crosses(D); x = cr[cr.team == team]; lab = pd.Series(_labels(D, team, x), index=x.index)
    cg = cross_goals(D, team); led = x.index.isin(cg.cid)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: open-play crosses (n={len(x)}, {x.completed.mean() * 100:.0f}% '
                        f'completed; left {int((x.side == "left").sum())}, right {int((x.side == "right").sum())}; '
                        f'{cg.sid.nunique()} goals within 10 s)')
        + '<br><sup>red = last cross before a goal within 10 s (one per goal), star = the goal shot (size = xG) · '
          'hover an end point for crosser, receiver and xG within 10 s</sup>')
    hov = lambda s: [f'{lab[i]} · {r.clock}<br>{r.player}'
                     + (f' → {r.receiver}' if isinstance(r.receiver, str) else '')
                     + f'<br>xG within 10 s {r.xg10:.2f}' for i, r in s.iterrows()]
    nongoal = []
    for msk, col, nm, op in ((~x.completed & ~led, C['grey'], 'not completed', .3),
                             (x.completed & ~led, C['orange'], 'completed', .6)):
        s = x[msk]; gp.add_segments(fig, s.x0, s.y0, s.x1, s.y1, col, nm, hov(s), opacity=op)
        nongoal += [len(fig.data) - 2, len(fig.data) - 1]
    s = x[led]
    gp.add_segments(fig, s.x0, s.y0, s.x1, s.y1, C['red'], 'last cross before a goal', hov(s), width=2, opacity=.9)
    gs = cg.drop_duplicates('sid')
    glab = gc.match_labels(D['matches'], team).reindex(gs.match_id).values
    fig.add_trace(go.Scatter(
        x=gs.x, y=gs.y, mode='markers', name=f'goal ({len(gs)})',
        text=[f'{m} · {c}<br>GOAL {p} · xG {g:.2f}' for m, c, p, g in zip(glab, gs.clock, gs.playerName, gs.xg)],
        hovertemplate='%{text}<extra></extra>',
        marker=dict(symbol='star', size=(12 + 45 * gs.xg).tolist(), color=C['red'],
                    line=dict(color=C['ink'], width=1))))
    fig.update_layout(meta=dict(gm_js=['goals_only'], nongoal=nongoal))
    return _final_third(fig, 600, labels=False)


def crossers(D, team, min_crosses=5):
    """Per crosser: crosses, side, completion %, xG within 10 s per 100 crosses, main receivers."""
    cr = crosses(D); x = cr[cr.team == team]; g = x.groupby('player')
    out = pd.DataFrame({'crosses': g.size(), 'left_pct': (x.side == 'left').groupby(x.player).mean() * 100,
                        'completed_pct': g.completed.mean() * 100, 'xg_per_100': g.xg10.mean() * 100})
    out['main_receivers'] = x[x.completed].groupby('player').receiver.agg(
        lambda v: ', '.join(f'{bu._surname(p)} ({n})' for p, n in v.value_counts().head(3).items()))
    out.index.name = 'crosser'
    return out[out.crosses >= min_crosses].sort_values('crosses', ascending=False).round(1)


CROSS_CORNERS = {'tr': 'High volume, high completion', 'tl': 'Low volume, high completion',
                 'br': 'High volume, low completion', 'bl': 'Low volume, low completion'}


def fig_crosses_league(ep, D, team, logos=None):
    """League scatter: open-play crosses per match vs % completed, corners labelled (CROSS_CORNERS)."""
    fig = pg._league_scatter(team_table(ep, D), team, 'crosses_pm', 'cross_cmp_pct', 'Open-play crosses per match',
                             '% of crosses completed',
                             gc.titled('Crossing volume vs completion (one point per team)')
                             + '<br><sup>dashed lines = league averages · hover a team for its values</sup>',
                             logos=logos)
    return _corner_pills(fig, CROSS_CORNERS)


VOLUME_QUALITY_CORNERS = {'tr': 'High volume, high quality', 'tl': 'Low volume, high quality',
                          'br': 'High volume, low quality', 'bl': 'Low volume, low quality'}


def fig_volume_vs_quality(ep, D, team, logos=None):
    """League scatter: open-play shots per match vs xG per shot, corners labelled (VOLUME_QUALITY_CORNERS)."""
    fig = pg._league_scatter(team_table(ep, D), team, 'shots_pm', 'xg_per_shot', 'Open-play shots per match',
                             'xG per shot', gc.titled('Shot volume vs shot quality in settled attacks (one point per '
                                                      'team)') + '<br><sup>dashed lines = league averages</sup>',
                             yfmt='.3f', logos=logos)
    return _corner_pills(fig, VOLUME_QUALITY_CORNERS)


def fig_xg_chain(ep, D, team):
    """Bars per match: xG -> xGOT -> goals, team vs league average team."""
    import plotly.graph_objects as go
    tt = team_table(ep, D); name = gc.display_name(team); k = ['xg_pm', 'xgot_pm', 'goals_pm']
    lab = ['xG (chances)', 'xGOT (placement)', 'goals']
    fig = go.Figure()
    fig.add_bar(x=lab, y=tt[k].mean().values, name='league average team', marker_color=C['grey'],
                hovertemplate='league: %{y:.2f} per match<extra></extra>')
    fig.add_bar(x=lab, y=tt.loc[team, k].values, name=name, marker_color=C['blue'],
                text=[f'{v:.2f}' for v in tt.loc[team, k]], textposition='outside',
                hovertemplate=name + ': %{y:.2f} per match<extra></extra>')
    return _layout(fig, gc.titled(f'{name}: from chance to goal in settled attacks (per match)')
                   + '<br><sup>xG = chance quality before the shot · xGOT = after the shot, from where it crossed the '
                     'line (0 if off target or blocked)</sup>', height=400, barmode='group',
                   yaxis=dict(gridcolor=C['grid']), legend=dict(orientation='h', y=-0.15))


def fig_goal_mouth(D, team):
    """On-target open-play shots seen from the pitch (the shooter's view): goals red, saves blue, size = xGOT."""
    import plotly.graph_objects as go
    fs = finishing_shots(D); x = fs[(fs.team == team) & fs.on_target]; lab = _labels(D, team, x)
    fig = go.Figure()
    fig.add_shape(type='rect', x0=GOAL_Y[0], x1=GOAL_Y[1], y0=0, y1=BAR_Z, line=dict(color=C['ink'], width=4),
                  layer='below')
    fig.add_shape(type='line', x0=GOAL_Y[0] - 2, x1=GOAL_Y[1] + 2, y0=0, y1=0, line=dict(color=C['grid'], width=2),
                  layer='below')
    for gl, col, nm in ((False, C['blue'], 'saved'), (True, C['red'], 'goal')):
        s = x[x.goal == gl]; lb = lab[(x.goal == gl).values]
        hv = [f'{m} · {c}<br>{p}<br>xG {a:.2f} → xGOT {b:.2f}' for m, c, p, a, b in
              zip(lb, s.clock, s.playerName, s.xg, s.xgot)]
        fig.add_scatter(x=s.q_goal_mouth_y, y=s.q_goal_mouth_z, mode='markers', name=f'{nm} ({len(s)})', text=hv,
                        hovertemplate='%{text}<extra></extra>',
                        marker=dict(size=(8 + 30 * s.xgot).tolist(), color=col, opacity=.75,
                                    line=dict(color=C['surface'], width=1)))
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: where on-target shots crossed the line (n={len(x)}, '
                                  f'{x.xgot.sum():.1f} xGOT, {int(x.goal.sum())} goals)')
                   + '<br><sup>seen from the pitch · size = xGOT · Opta goal-mouth coordinates</sup>', height=380,
                   xaxis=dict(range=[GOAL_Y[1] + 1.5, GOAL_Y[0] - 1.5], showgrid=False, zeroline=False,
                              showticklabels=False, scaleanchor='y', scaleratio=(1.0 / (GOAL_Y[1] - GOAL_Y[0]) * 7.32)
                              / (2.44 / BAR_Z)),
                   yaxis=dict(range=[-3, BAR_Z + 6], showgrid=False, zeroline=False, showticklabels=False),
                   legend=dict(orientation='h', y=-0.05))


def _player_bars(tab, cols, title, height_per=34):
    import plotly.graph_objects as go
    p = tab.iloc[::-1]; lab = [f'{n} ({ROLE_ABBR.get(r, r)})' for n, r in zip(p.index, p.role)]
    fig = go.Figure()
    for col, name, c, kind in cols:
        tot = col.replace('_p90', '')
        cd = np.c_[p.minutes, p[tot]]
        tmpl = '%{y}<br>' + name + ': %{x:.2f} per 90 (%{customdata[1]:.1f} in %{customdata[0]:.0f} min)<extra></extra>'
        if kind == 'bar':
            fig.add_bar(y=lab, x=p[col], name=name, orientation='h', marker=dict(color=c), customdata=cd,
                        hovertemplate=tmpl)
        else:
            fig.add_scatter(y=lab, x=p[col], mode='markers', name=name, customdata=cd, hovertemplate=tmpl,
                            marker=dict(symbol=kind, size=11, color=c, line=dict(color=C['surface'], width=1)))
    return _layout(fig, title, height=140 + height_per * len(p), barmode='group',
                   xaxis=dict(title='per 90 minutes', gridcolor=C['grid']), legend=dict(orientation='h', y=-0.12))


def fig_shooters(D, team, min_minutes=270, top=10):
    # horizontal grouped bars stack the first trace at the bottom: add xGOT before xG so xG reads first
    fig = _player_bars(
        shooters(D, team, min_minutes).head(top),
        [('xgot_p90', 'xGOT', C['aqua'], 'bar'), ('xg_p90', 'xG', C['blue'], 'bar'),
         ('goals_p90', 'goals', C['red'], 'diamond')],
        gc.titled(f'{gc.display_name(team)}: shooters in settled attacks (per 90, ≥ {min_minutes} min)')
        + '<br><sup>xG = chances · xGOT = where the shots went · diamond = goals</sup>')
    return fig.update_layout(legend=dict(traceorder='normal'))


def fig_creators(D, team, min_minutes=270, top=10):
    """Two bars per player: xA per 90 (= xG of the shots right after the player's pass; bottom axis) and box entries
    per 90 (top axis)."""
    import plotly.graph_objects as go
    p = creators(D, team, min_minutes).head(top).iloc[::-1]
    lab = [f'{n} ({ROLE_ABBR.get(r, r)})' for n, r in zip(p.index, p.role)]
    fig = go.Figure()
    fig.add_bar(y=lab, x=p.xa_p90, name='xA per 90 (xG of the shots assisted)', orientation='h',
                marker_color=C['orange'], customdata=np.c_[p.minutes, p.xa, p.shot_assists], offsetgroup='a',
                hovertemplate='%{y}<br>xA: %{x:.2f} per 90 (%{customdata[1]:.2f} xA from %{customdata[2]:.0f} '
                              'shot assists, %{customdata[0]:.0f} min)<extra></extra>')
    fig.add_bar(y=lab, x=p.box_entries_p90, name='box entries per 90 (top axis)', orientation='h', xaxis='x2',
                marker_color=C['aqua'], customdata=np.c_[p.box_entries, p.crosses_completed], offsetgroup='b',
                hovertemplate='%{y}<br>box entries: %{x:.2f} per 90 (%{customdata[0]:.0f}; '
                              '%{customdata[1]:.0f} completed crosses in total)<extra></extra>')
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: chance creators in settled attacks (per 90, ≥ '
                                  f'{min_minutes} min)')
                   + '<br><sup>orange = xA: xG of the shots right after the player\'s pass (bottom axis) · green = '
                     'box entries by pass, cross or carry (top axis)</sup>',
                   height=170 + 40 * len(p), barmode='group',
                   xaxis=dict(title='xA per 90', gridcolor=C['grid']),
                   xaxis2=dict(title='box entries per 90', overlaying='x', side='top', showgrid=False,
                               tickformat='.1f', rangemode='tozero'),
                   legend=dict(orientation='h', y=-0.12), margin=dict(t=130))


# ------------------------------------------------------------------ profile map
PROFILE_X = ('Width', [('wing_touch_pct', +1), ('crosses_pm', +1), ('entry_cross_share_pct', +1),
                       ('entry_centre_pct', -1)])
PROFILE_Y = ('Threat', [('xg_per_100', +1), ('box_pct', +1), ('shot_pct', +1), ('xg_per_shot', +1)])
PROFILE_QUADRANTS = {'tr': 'Wide and dangerous', 'tl': 'Central and dangerous', 'br': 'Wide, little threat',
                     'bl': 'Central, little threat'}
PROFILE_SHORT = {'wing_touch_pct': '% last-third touches on the wings', 'crosses_pm': 'crosses per match',
                 'entry_cross_share_pct': '% box entries by cross', 'entry_centre_pct': '% box entries from the centre',
                 'xg_per_100': 'open-play xG per 100 episodes', 'box_pct': '% reaching the box',
                 'shot_pct': '% with a shot', 'xg_per_shot': 'xG per shot'}


def profile_table(ep, D):
    from fmptool.common import display as gd
    tab = team_table(ep, D); out = {}
    for nm, spec in (PROFILE_X, PROFILE_Y):
        s, p, _ = gd.composite_scores(tab, spec); out[f'{nm.lower()}_score'] = s; out[f'{nm.lower()}_pct'] = p
    return pd.DataFrame(out).round(2).sort_values('threat_pct', ascending=False)


def fig_finishing_profile(ep, D, team, logos=None):
    from fmptool.common import display as gd
    return gd.fig_profile_map(team_table(ep, D), team, PROFILE_X, PROFILE_Y,
                              title=gc.titled('Wide vs central, and how dangerous'),
                              subtitle='League percentile of each composite index (50 = league midpoint) · hover a '
                                       'team for the metrics behind it',
                              quadrants=PROFILE_QUADRANTS, logos=logos, labels=PROFILE_SHORT)


# ------------------------------------------------------------------ last-third passing network (reuses bu widget)
def finishing_passes(D, team):
    """Completed open-play passes that start AND end in the final third (finishing phase); receiver = next own
    on-ball player."""
    t = D['touches']; o = t[t.own & (t.team == team)]
    nxt = o.groupby('seq_id')[['playerName', 'role']].shift(-1)
    p = o[(o.typeId == 1) & (o.outcome == 1)].assign(receiver=nxt.playerName, receiver_role=nxt.role)
    keep = ((p.phase == 'finishing') & (p.q_end_x >= gc.THIRD2) & p.receiver.notna()
            & (p.playerName != p.receiver))
    return p[keep]


def network_passes(D, team, xi_overrides=None):
    """Last-third passes with the same striker-slot fix as pg.network_passes (XI player in the mirror slot of his XI
    position counted in his XI position)."""
    from fmptool.gamemodel import lineup as gl
    roles = bu.team_roles(D, team)
    xi = gl.common_xi(D, team, roles=[r for r in bu.ROLE_ORDER if r in roles], overrides=xi_overrides)
    xi_role = {p: r for p, r in zip(xi.player, xi.role) if isinstance(p, str)}
    p = finishing_passes(D, team).copy()
    for who, col in (('playerName', 'role'), ('receiver', 'receiver_role')):
        home = p[who].map(xi_role); swap = home.notna() & (p[col].map(pg._mirror) == home)
        p.loc[swap, col] = home[swap]
    return p[p.role.isin(roles) & p.receiver_role.isin(roles)], xi, roles


def network_data(D, team, xi_overrides=None):
    """Same payload as pg.network_data, built from the last-third passes."""
    p, xi, roles = network_passes(D, team, xi_overrides)
    g = (p.groupby(['playerName', 'role', 'receiver', 'receiver_role'])
         .agg(n=('x', 'size'), sx0=('x', 'sum'), sy0=('y', 'sum'), sx1=('q_end_x', 'sum'), sy1=('q_end_y', 'sum'))
         .reset_index())
    main_role = pg._main_role(D, team); mins = _minutes(D, team)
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


ZONE_SPLITS = (                 # zone splits the network's touch shading can switch between (first = default)
    ('18 zones', ZONE18_X, ZONE18_Y, ZONE18_CHANNELS),
    ('5 lanes', (gc.THIRD2, 83.0, 94.2, 100.0), tuple(min(v, 100.0) for v in gc.LANE_EDGES), tuple(gc.LANES)),
)

# injected into the finishing copy of bu._PN_JS only: a 'Zones' toggle that swaps the touch-shading grid
_ZONE_JS_FN = """
function setSplit(i){                              // swap the touch-shading grid (cells, lane totals, guide lines)
  const z = D.splits[i]; D.split = i; D.touch = z.touch; D.tx = z.tx; D.ty = z.ty; D.lanes = z.lanes; touchMax = null;
  D.fig.layout.shapes = (D.fig.layout.shapes || []).filter(s => s.name !== 'zguide').concat(z.guides);
}
"""
_ZONE_JS_BAR = """  list.appendChild(bar);
  if (D.splits){
    const zb = document.createElement('div'); zb.className = 'pn-bar';
    const t = document.createElement('span'); t.textContent = 'Zones';
    t.style.cssText = 'font-size:12px;color:#52514e;align-self:center;margin-right:2px';
    zb.appendChild(t);
    D.splits.forEach((z, i) => { const b = document.createElement('button'); b.textContent = z.name;
      if (i === D.split) b.style.cssText = 'font-weight:700;border-color:#52514e';
      b.onclick = () => { setSplit(i); build(); draw(); }; zb.appendChild(b); });
    list.appendChild(zb);
  }
"""


def _touch_grid(o, tx, ty):
    """Touches per player per cell (depth band-major), for the widget's zone shading."""
    tx, ty = np.asarray(tx, float), np.asarray(ty, float)
    ix = np.clip(np.digitize(o.x, tx) - 1, 0, len(tx) - 2); iy = np.clip(np.digitize(o.y, ty) - 1, 0, len(ty) - 2)
    cnt = pd.crosstab(o.playerName, ix * (len(ty) - 1) + iy).reindex(
        columns=range((len(tx) - 1) * (len(ty) - 1)), fill_value=0)
    return {p: [int(v) for v in r] for p, r in cnt.iterrows()}


def finishing_network_widget(D, team, xi_overrides=None, min_pair=4, min_involvements=8, height=640, touches=True):
    """Interactive last-third passing network by position with the player checklist (same widget as the build-up and
    progression networks; passes start AND end in the final third). touches (default on, as in the build-up
    network): shade the final third by the share of the selected players' last-third touches per zone, with lane /
    channel totals on the right - this replaces the separate 'where last-third touches happen' map. A 'Zones' toggle
    switches the grid (ZONE_SPLITS): the 18-zone model (zones 13-18: two depth bands, x 66.7-83.3 and 83.3-100, x
    three equal-width channels; default) or the 5 lanes used elsewhere in the report (depth bands to the box line,
    the six-yard line and the goal line)."""
    import json, uuid
    from fmptool.common import plotting as gp
    data = network_data(D, team, xi_overrides)
    xr = [gc.THIRD2 - 7, 103.5]                      # room left of x = 66.7 for deep nodes' labels; goal fully shown
    r_margin = 120 if touches else 10
    fig = gp.plotly_pitch(height=height)
    fig.update_layout(title=None, margin=dict(t=10, b=10, l=10, r=r_margin), paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(range=xr))
    js = bu._PN_JS
    title = gc.titled(f'{gc.display_name(team)}: passing network in the final third')
    if touches:
        # pitch markings (touchlines, box, six-yard box, goal, arc, spot) above the zone shading, guides below it
        keep = [sh for sh in fig.layout.shapes if not (sh.type == 'line' and sh.x0 == sh.x1 == 50)]
        # darker than the zones' white borders, so the box stays readable where its edge meets a zone line
        fig.layout.shapes = tuple(sh.update(layer='above', line=dict(color=C['ink2'], width=1.5))
                                  if sh.type != 'line' else sh for sh in keep)
        t = D['touches']; o = t[t.own & (t.team == team) & (t.phase == 'finishing')]
        guide = lambda y: dict(type='line', name='zguide', x0=xr[0], x1=100, y0=y, y1=y, xref='x', yref='y',
                               line=dict(color='#e1e0d9', width=1, dash='dash'), layer='below')
        splits = [dict(name=nm, tx=[round(v, 2) for v in tx], ty=[round(v, 2) for v in ty], lanes=list(lanes),
                       touch=_touch_grid(o, tx, ty), guides=[guide(round(y, 2)) for y in ty[1:-1]])
                  for nm, tx, ty, lanes in ZONE_SPLITS]
        data.update(splits=splits, split=0)                               # setSplit(0) fills touch / tx / ty / lanes
        for k in ('let touchN = 0, touchMax = null;\n', '  list.appendChild(bar);\n', 'build(); draw();\n})();'):
            assert js.count(k) == 1, f'zone toggle: {k!r} not found once in bu._PN_JS (buildup changed?)'
        js = (js.replace('build-up touches', 'last-third touches')         # labels inside the shared widget script
              .replace('let touchN = 0, touchMax = null;\n', 'let touchN = 0, touchMax = null;\n' + _ZONE_JS_FN)
              .replace('  list.appendChild(bar);\n', _ZONE_JS_BAR)
              .replace('build(); draw();\n})();', 'if (D.splits) setSplit(D.split || 0);\nbuild(); draw();\n})();'))
        title = gc.titled(f'{gc.display_name(team)}: passing network in the final third, on where last-third '
                          'touches happen')
    sub = (f'dot = average position of passes and receptions · size = involvements · arrow = passer → receiver '
           f'(≥{min_pair} passes that way; double arrow = both ways) · width = passes on the link'
           + (" · shading = share of the selected players' last-third touches per zone (switch the zone grid next to "
              "the player list)" if touches else '')
           + f' · {data["n_matches"]} matches · tick players to rebuild the network from the passes between them')
    data.update(fig=json.loads(fig.to_json()), minPair=min_pair, minInv=min_involvements, minShare=15, abbr=ROLE_ABBR,
                edgeRgb=','.join(map(str, bu.EDGE_RGB)), grey=C['grey'], ink=C['ink'], blue=C['blue'],
                xiTitle='Most common XI' + (' (analyst picks)' if xi_overrides else ''))
    uid = 'pn-' + uuid.uuid4().hex[:8]
    width = int((height - 20) * (xr[1] - xr[0]) * 1.05 / (106 * .68)) + 20 + r_margin
    frag = (bu._PN_CSS
            + f'<div class="pn-wrap" id="{uid}"><div class="pn-plot" style="height:{height}px;width:{width}px"></div>'
            f'<div class="pn-side"><div class="pn-list" style="max-height:{height - 30}px"></div>'
            '<div class="pn-status"></div></div></div>'
            + '<script>' + js.replace('__ID__', uid).replace('__DATA__', json.dumps(data, ensure_ascii=False))
            .replace('</', '<\\/') + '</script>')
    return bu.PassNetworkWidget(frag, title, sub, height)


def pass_involvement(D, team, include_keeper=False, min_minutes=270):
    """Players most involved in the last-third passing (same passes as the network); same columns as
    bu.pass_involvement, so it feeds gr._player_podium."""
    p = finishing_passes(D, team); seg = D['segments'][D['segments'].team == team]
    tab = pd.DataFrame({'made': p.groupby('playerName').size(), 'received': p.groupby('receiver').size()})
    tab = tab.fillna(0).astype(int); tab['total'] = tab.made + tab.received
    tab['position'] = pg._main_role(D, team).reindex(tab.index)
    tab['minutes'] = (seg.groupby('player').sec.sum() / 60).reindex(tab.index).fillna(0).round().astype(int)
    for c in ('made', 'received', 'total'): tab[f'{c}_p90'] = tab[c] / tab.minutes.clip(lower=1) * 90
    tab = tab[tab.minutes >= min_minutes]
    if not include_keeper: tab = tab[tab.position != 'goalkeeper']
    tab.index.name = 'player'
    return tab.sort_values(['total_p90', 'total'], ascending=False)


def _stat_podium(tab, team_name, title, stats, who, top=3, n_list=5):
    """Headshot podium in the report's podium style (rank 1 in the middle) plus a ranked list of the next n_list.
    tab: player-indexed table with 'role' and 'minutes'. stats: two (per-90 column, total column, label, per-90 format,
    total format) tuples. who: row -> extra text under the name on the cards."""
    import html
    from fmptool.gamemodel import report as gr
    rows = list(tab.head(top + n_list).iterrows())
    pos = lambda r: ROLE_ABBR.get(r.role, str(r.role)) if isinstance(r.role, str) else ''
    val = lambda r, c, f: format(r[c], f)

    def card(rank, pl, r):
        p = gr.find_portrait(pl, team_name); img = gr._data_uri(p) if p else gr._SILHOUETTE
        st = ''.join(f'<div class="stat st2">{val(r, c90, f90)}<span> ({val(r, ct, ft)}) {html.escape(lab)}</span>'
                     '</div>' for c90, ct, lab, f90, ft in stats)
        return (f'<div class="pcard r{rank}"><div class="rank">{rank}</div><div class="ph">'
                f'<img alt="{html.escape(pl)}" src="{img}"></div><div class="role">{html.escape(pl)}</div>{st}'
                f'<div class="who">{html.escape(pos(r))} · {int(r.minutes)}′ · {html.escape(who(r))}</div></div>')
    cards = [card(i + 1, pl, r) for i, (pl, r) in enumerate(rows[:top])]
    order = [cards[1], cards[0], cards[2]] if len(cards) == 3 else cards
    head = ('<tr class="hd"><td></td><td></td>'
            + ''.join(f'<td class="st">{html.escape(lab)} /90 (total)</td>' for _, _, lab, _, _ in stats)
            + '<td class="nt">position · minutes</td></tr>')
    lst = ''.join(f'<tr><td class="rk">{i + top + 1}</td><td>{html.escape(pl)}</td>'
                  + ''.join(f'<td class="st">{val(r, c90, f90)} <span class="tot">({val(r, ct, ft)})</span></td>'
                            for c90, ct, _, f90, ft in stats)
                  + f'<td class="nt">{html.escape(pos(r))} · {int(r.minutes)}′</td></tr>'
                  for i, (pl, r) in enumerate(rows[top:]))
    return (f'<div class="podium-wrap"><div class="cap">{html.escape(title)}</div><div class="podium">'
            f'{"".join(order)}</div><table class="ranklist"><tbody>{head if lst else ""}{lst}</tbody></table></div>')


def _shooter_podium(tab, team_name, title, top=3, n_list=5):
    """Shooters (shooters() table): xG and goals per 90, season totals in brackets."""
    return _stat_podium(tab, team_name, title, [('xg_p90', 'xg', 'xG', '.2f', '.1f'),
                                                ('goals_p90', 'goals', 'goals', '.2f', '.0f')],
                        lambda r: f'{int(r.shots)} shots, xGOT {r.xgot:.1f}', top, n_list)


def _creator_podium(tab, team_name, title, top=3, n_list=5):
    """Creators (creators() table, sorted by xA per 90): xA and box entries per 90, season totals in brackets."""
    return _stat_podium(tab, team_name, title, [('xa_p90', 'xa', 'xA', '.2f', '.2f'),
                                                ('box_entries_p90', 'box_entries', 'box entries', '.2f', '.0f')],
                        lambda r: f'{int(r.shot_assists)} shot assists', top, n_list)


# ------------------------------------------------------------------ report chapter
QUESTIONS_FINISHING = {         # keys are internal ids only; display order in SECTION_ORDER
    'Q6': 'Passing Network',    # right after the league context, as in build-up and progression
    'Q1': 'Box Access',
    'Q2': 'Chance Creation',
    'Q3': 'Left vs Right',
    'Q4': 'Crossing',
    'Q5': 'Shot Quality and Finishing',
    'Q7': 'Shooters and Creators',
}
SECTION_ORDER = ('Q6', 'Q1', 'Q2', 'Q5', 'Q4', 'Q3', 'Q7')     # Shot Quality and Finishing, then Crossing

FINISHING_METHOD = """
**Glossary**
- **Last-third episode**: consecutive own-team actions in the final third (x >= 66.7) within one possession sequence.
  Set-piece sequences (corners, penalties, final-third free kicks, throw-ins into the box) and the first 10 s after an
  open-play regain (attacking transition, covered in part 2) are excluded; attacks that began with a regain count
  once they are older than 10 s.
- **Outcome**: shot (an open-play shot inside the episode), set piece won (the next sequence is the team's own set
  piece), back to the middle third, kept (stoppage, e.g. a throw-in outside the box or the end of a half), lost.
- **Box reached**: a touch in the box or a completed pass into it during the episode.
- **Shot creation** (action just before the shot): cross (Opta cross flag); cut-back (completed pass from x >= 85
  outside the centre lane played backwards, not a cross - or Opta's own pull-back flag); through ball (Opta flag);
  pass; own action / carry (the shooter's own previous event, e.g. a dribble or a recovery); rebound / loose ball
  (the previous event was a shot, an opponent touch or a teammate's uncontrolled touch). Opta logs no receptions, so a
  pass received and carried before the shot still counts as that pass. **'Pass'** is our own label, not an Opta
  category: it means any other completed pass by a teammate (Opta flags only crosses, through balls and pull-backs);
  the same word is used for box entries by a completed pass that is not a cross.
- **Goal sequences** (shot map): click a goal to replay the possession sequence that led to it - every on-ball action
  of both teams and the carries in between, at most the last 20 s before the goal.
- **Box entry**: completed pass or carry from outside the box into it, started in the final third; side = where it
  starts (left = left wing + left half-space). **xG within 10 s**: open-play xG of shots in the same sequence within
  10 s of the entry or cross (one shot can follow two entries). On the cross map, a goal within 10 s is credited
  only to the last cross before it (one cross per goal).
- **xG proxy**: logistic model on league shots (distance, angle, header, direct free kick, fast break, set piece,
  Opta big-chance flag), no freeze frames. Open-play shots only: set-piece shots, penalties and own goals are left out.
- **xGOT** (post-shot xG): a second model on the league's on-target shots (goals and saves; blocked shots, own goals
  and penalties left out) using the pre-shot xG and where the shot crossed the goal line (Opta goal-mouth
  coordinates). Off-target and blocked shots have xGOT 0. xGOT minus xG = value added (or lost) by where the shots
  went; goals minus xGOT = how the goalkeepers did against them.
- **xA** (expected assists): the xG of the shot that a pass leads to, credited to the passer of the last completed
  pass before the shot ('shot assist'); our proxy, built on the same xG model. xG assisted and xA are the same number.
- **Passing network**: completed open-play passes that start and end in the final third, same rules as the other
  networks (most-common-XI striker slot fix included).

**Limits**
- No tracking data: we do not know who was in the box when a cross or cut-back arrived, how deep the opponent
  defended or whether a pass beat a line. Rebound / loose-ball shots are the closest sign of box presence we have.
- The xG proxy sees no defenders or keeper position, and Opta's big-chance flag is a judgement that partly reflects
  the outcome. Treat xG differences of a few hundredths, and anything from 10-30 shots, as noise.
- xGOT is fitted on about 1,100 on-target shots. It cannot see shot speed, deflections, screening or where the keeper
  stood, and the goal-mouth coordinates are entered by Opta's coders. Use it to describe placement and keeper
  performance, not as a finishing-skill rating.
- The cut-back rule is ours (Opta's pull-back flag only covers passes from the byline area).
"""


def finishing_findings(ep, D, team):
    """Auto-generated, number-backed statements per section."""
    from fmptool.gamemodel import report as gr
    R, P = gr._rank, gr._pct
    x = ep[ep.team == team]; tt = team_table(ep, D); name = gc.display_name(team); T = tt.loc[team]; F = {}
    pt = profile_table(ep, D); px, py = pt.loc[team, 'width_pct'], pt.loc[team, 'threat_pct']
    quad = PROFILE_QUADRANTS[('t' if py >= 50 else 'b') + ('r' if px >= 50 else 'l')]
    F['league'] = [
        f'{name} have {len(x)} last-third episodes in {x.match_id.nunique()} matches ({T.episodes_pm:.1f} per match, '
        f'{R(tt.episodes_pm, team)}).',
        f'{P(T.box_pct)} reach the box ({R(tt.box_pct, team)}), {P(T.shot_pct)} produce a shot ({R(tt.shot_pct, team)})'
        f' and {P(T.lost_pct)} are lost ({R(tt.lost_pct, team)}).',
        f'Open-play xG from settled attacks: {T.xg_pm:.2f} per match ({R(tt.xg_pm, team)}; league average '
        f'{tt.xg_pm.mean():.2f}), {T.goals_pm:.2f} goals.',
        f'Profile map: Width at the {gr._ord(int(round(px)))} league percentile, Threat at the '
        f'{gr._ord(int(round(py)))} - "{quad.lower()}" side of '
        'the map.',
    ]
    nw, _, _ = network_passes(D, team); ab = lambda r: ROLE_ABBR.get(r, r)
    links = nw.groupby(['playerName', 'receiver']).size().nlargest(3)
    made = nw.groupby('role').size() / len(nw) * 100; got = nw.groupby('receiver_role').size() / len(nw) * 100
    inv = pass_involvement(D, team).head(3)
    F['Q6'] = [
        f'{len(nw)} completed open-play passes inside the final third between the 11 most played positions '
        f'({len(nw) / max(nw.match_id.nunique(), 1):.0f} per match).',
        'Most frequent links: ' + ', '.join(f'{bu._surname(a)} → {bu._surname(b)} {n}' for (a, b), n in links.items())
        + '.',
        'Positions making the most of these passes: '
        + ', '.join(f'{ab(r)} {v:.0f}%' for r, v in made.nlargest(3).items())
        + '; receiving the most: ' + ', '.join(f'{ab(r)} {v:.0f}%' for r, v in got.nlargest(3).items()) + '.',
        'Most involved per 90 (≥ 270 min): ' + ', '.join(f'{p} {r.total_p90:.1f}' for p, r in inv.iterrows()) + '.',
    ]
    st = outcome_mix(x, 'state').reindex(STATES)
    v = lambda s, c: st.loc[s, c] if s in st.index and pd.notna(st.loc[s, c]) else np.nan
    best = best_entries(D, team)
    F['Q1'] = [
        f'{P(T.box_pct)} of last-third episodes reach the box ({R(tt.box_pct, team)}; league {P(tt.box_pct.mean())}) '
        f'and {P(T.shot_pct)} produce an open-play shot ({R(tt.shot_pct, team)}; league {P(tt.shot_pct.mean())}).',
        f'{P(T.shots_outside_box_pct)} of open-play shots are taken from outside the box '
        f'({R(tt.shots_outside_box_pct, team)}; league {P(tt.shots_outside_box_pct.mean())}), '
        f'{T.shots_outside_box_pm:.1f} per match ({R(tt.shots_outside_box_pm, team)}).',
        f'{T.box_entries_pm:.1f} box entries per match ({R(tt.box_entries_pm, team)}): pass {T.entry_pass_pm:.1f}, '
        f'cross {T.entry_cross_pm:.1f} ({R(tt.entry_cross_pm, team)}), carry {T.entry_carry_pm:.1f}.',
        f'Most xG within 10 s per entry (lane and method, ≥ {BEST_MIN_ENTRIES} entries): ' + ', '.join(
            f'{b["label"]} {b["xg_per_entry"]:.3f} (n={b["entries"]}; {gr._ord(b["rank"])} of {b["n_teams"]}, '
            f'league avg {b["league_avg"]:.3f})' for b in best) + '.',
    ]
    ct = creation_table(D, team); top = ct.sort_values('xg_pm', ascending=False).head(3)
    F['Q2'] = [
        f'{T.shots_pm:.1f} open-play shots per match from settled attacks ({R(tt.shots_pm, team)}), {T.xg_pm:.2f} xG.',
        'Biggest sources of xG per match: ' + ', '.join(
            f'{k} {r.xg_pm:.2f} (league {r.league_xg_pm:.2f}, rank {int(r.rank_xg_pm)})' for k, r in top.iterrows())
        + '.',
        'xG per shot by source (team vs league): ' + ', '.join(
            f'{k} {r.xg_per_shot:.3f} vs {r.league_xg_per_shot:.3f}' for k, r in ct.iterrows() if r.shots >= 5) + '.',
    ]
    sd = side_table(D, team).reset_index()
    F['Q3'] = [
        f'Box entries start left {P(T.entry_left_pct)}, centre {P(T.entry_centre_pct)}, right {P(T.entry_right_pct)} '
        f'(league {P(tt.entry_left_pct.mean())} / {P(tt.entry_centre_pct.mean())} / {P(tt.entry_right_pct.mean())}).',
        'Main method per side: ' + '; '.join(
            f'{s} ' + ', '.join(f'{r.method} {int(r.entries)}' for r in sd[sd.side == s]
                                .sort_values('entries', ascending=False).itertuples()) for s in SIDES) + '.',
    ]
    cs = crossers(D, team).head(3)
    F['Q4'] = [
        f'{T.crosses_pm:.1f} open-play crosses per match ({R(tt.crosses_pm, team)}), {P(T.cross_cmp_pct)} completed '
        f'({R(tt.cross_cmp_pct, team)}; league {P(tt.cross_cmp_pct.mean())}).',
        f'{T.cross_xg_per_100:.1f} xG within 10 s per 100 crosses ({R(tt.cross_xg_per_100, team)}; league '
        f'{tt.cross_xg_per_100.mean():.1f}).',
        'Main crossers: ' + ', '.join(f'{p} {int(r.crosses)} ({r.completed_pct:.0f}% completed)'
                                      for p, r in cs.iterrows()) + '.',
    ]
    F['Q5'] = [
        f'{T.xg_per_shot:.3f} xG per shot ({R(tt.xg_per_shot, team)}; league {tt.xg_per_shot.mean():.3f}); '
        f'{P(T.big_chance_pct)} big chances ({R(tt.big_chance_pct, team)}).',
        f'{P(T.on_target_pct)} of shots on target ({R(tt.on_target_pct, team)}).',
        f'Per match: xG {T.xg_pm:.2f} → xGOT {T.xgot_pm:.2f} ({R(tt.xgot_pm, team)}) → goals {T.goals_pm:.2f}. '
        f'xGOT − xG {T.xgot_minus_xg_pm:+.2f} (league {tt.xgot_minus_xg_pm.mean():+.2f}); goals − xGOT '
        f'{T.goals_minus_xgot_pm:+.2f} (league {tt.goals_minus_xgot_pm.mean():+.2f}).',
    ]
    sh = shooters(D, team).head(3); cr_ = creators(D, team).head(3)
    F['Q7'] = [
        'Highest xG per 90 (≥ 270 min): ' + ', '.join(
            f'{p} {r.xg_p90:.2f} ({int(r.shots)} shots, xGOT {r.xgot:.1f}, {int(r.goals)} goals)'
            for p, r in sh.iterrows()) + '.',
        'Highest xA (xG of the shots assisted) per 90: ' + ', '.join(
            f'{p} {r.xa_p90:.2f} ({int(r.shot_assists)} shot assists, {int(r.box_entries)} box entries)'
            for p, r in cr_.iterrows()) + '.',
    ]
    return F


def finishing_note_context(ep, D, team, xi_overrides=None):
    """Every field available to the finishing note templates (same syntax as the other chapters):
    {box_pct:.0f}, {box_pct.rank}, {lost_pct.fewest}, {xg_pm.avg:.2f}, {link[1]}, {state[winning].box:.0f},
    {how[cross].xg_pm:.2f}, {how[cut-back].xg_per_shot.rank}, {side[right-carry].xg:.3f}, {shooter[1]},
    {creator[1]}, {crosser[1]}, {xgot.auc:.2f}, {n_matches}, {profile.width} ('74th'), {profile.quadrant}.
    List them with print(gr.note_fields(fn.finishing_note_context(ep_fin, D, TEAM)))."""
    from fmptool.gamemodel import report as gr
    NV, G, ns = gr.NoteValue, gr._Group, gr._ns
    tt = team_table(ep, D); x = ep[ep.team == team]; ab = lambda r: ROLE_ABBR.get(r, r); ctx = {}
    for c in tt.columns: ctx[c] = NV(tt.at[team, c], tt[c], team)
    per = {}
    for tm in tt.index:
        p, _, _ = network_passes(D, tm, xi_overrides if tm == team else None)
        per[tm] = len(p) / max(ep[ep.team == tm].match_id.nunique(), 1)
    per = pd.Series(per); ctx['pn_passes_pm'] = NV(per[team], per, team)
    nw, xi, _ = network_passes(D, team, xi_overrides)
    occ = pd.concat([nw[['role', 'playerName']].set_axis(['role', 'p'], axis=1),
                     nw[['receiver_role', 'receiver']].set_axis(['role', 'p'], axis=1)])
    main = occ.groupby('role').p.agg(lambda v: v.value_counts().index[0])
    lab = lambda r: f'{ab(r)} ({bu._surname(main.get(r, ""))})'
    links = nw.groupby(['role', 'receiver_role']).size().sort_values(ascending=False).head(5)
    ctx['link'] = G({i + 1: f'{lab(a)} → {lab(b)} {n}' for i, ((a, b), n) in enumerate(links.items())})
    inv = pass_involvement(D, team)
    xi_role = {p: r for p, r in zip(xi.player, xi.role) if isinstance(p, str)}     # same positions as the network
    pos = lambda p, r: ab(xi_role.get(p, r.position))
    # {involved[1]} = 'LWB (Dimarco): 12.3, 10.9, 23.1' = passes made, received, total per 90
    ctx['involved'] = G({i + 1: f'{pos(p, r)} ({bu._surname(p)}): {r.made_p90:.1f}, {r.received_p90:.1f}, '
                                f'{r.total_p90:.1f}' for i, (p, r) in enumerate(inv.head(5).iterrows())})
    st = outcome_mix(x, 'state').reindex(STATES).fillna(0)
    ctx['state'] = G({s: ns(n=int(r.n), box=NV(r.box), shot=NV(r.shot), back=NV(r['back to middle third']),
                            lost=NV(r.lost)) for s, r in st.iterrows()})
    ctx['n_matches'] = int(x.match_id.nunique()); ctx['n_episodes'] = len(x)
    ctx['shot_profile'] = VOLUME_QUALITY_CORNERS[_corner(tt, team, 'shots_pm', 'xg_per_shot')]   # volume vs quality
    ctx['box_profile'] = BOX_RANGE_CORNERS[_corner(tt, team, 'box_pct', 'shots_outside_box_pct')]  # box vs range
    ctx['cross_profile'] = CROSS_CORNERS[_corner(tt, team, 'crosses_pm', 'cross_cmp_pct')]   # volume vs completion
    pt = profile_table(ep, D); wp, tp = pt.at[team, 'width_pct'], pt.at[team, 'threat_pct']
    ctx['profile'] = ns(width=f'{gr._ord(int(round(wp)))}', threat=f'{gr._ord(int(round(tp)))}',
                        quadrant=PROFILE_QUADRANTS[('t' if tp >= 50 else 'b') + ('r' if wp >= 50 else 'l')].lower())
    ct = creation_table(D, team)
    fs = finishing_shots(D); xps = fs.groupby(['team', 'how']).xg.mean().unstack()   # xG per shot, every team
    # {xg_source[1]} = 'pass: 0.47 xG per match (highest of 20, league avg 0.27)'; {xgps_source[1]} likewise for xG per
    # shot (sources with >= TOP_SOURCE_MIN_SHOTS shots; league = teams with as many)
    for key, by, unit, d in (('xg_source', 'xg_pm', 'xG per match', 2),
                             ('xgps_source', 'xg_per_shot', 'xG per shot', 3)):
        ctx[key] = G()
        for i, r in enumerate(top_sources(D, team, by)):
            v = NV(r['value'], r['series'], team)
            ctx[key][i + 1] = (f'{r["how"]}: {r["value"]:.{d}f} {unit} ({v.rank}, league avg {r["league_avg"]:.{d}f}'
                               + (f'; {r["shots"]} shots' if by == 'xg_per_shot' else '') + ')')
    ctx['how'] = G({k: ns(shots_pm=NV(r.shots_pm), xg_pm=NV(r.xg_pm),
                          xg_per_shot=NV(r.xg_per_shot, xps[k], team) if k in xps else NV(r.xg_per_shot),
                          avg_shots_pm=NV(r.league_shots_pm), avg_xg_pm=NV(r.league_xg_pm),
                          avg_xg_per_shot=NV(r.league_xg_per_shot), shots=int(r.shots), goals=int(r.goals),
                          rank=int(r.rank_xg_pm)) for k, r in ct.iterrows()})
    sd = side_table(D, team)
    ctx['side'] = G({f'{s}-{m}': ns(n=int(r.entries), xg=NV(r.xg_per_entry), avg=NV(r.league_xg_per_entry))
                     for (s, m), r in sd.iterrows()})                   # {side[right-carry].xg:.3f}
    # {best_entry[1]} = 'right wing cross: 0.219 xG per entry (n=10; 3rd highest of 16, league avg 0.120)';
    # parts: {best_entry_v[1].label}, .n, .xg (with .rank / .avg among teams with >= BEST_MIN_LEAGUE such entries)
    ctx['best_entry'], ctx['best_entry_v'] = G(), G()
    for i, b in enumerate(best_entries(D, team)):
        v = NV(b['xg_per_entry'], b['series'], team)
        ctx['best_entry'][i + 1] = (f'{b["label"]}: {b["xg_per_entry"]:.3f} xG per entry (n={b["entries"]}; {v.rank}, '
                                    f'league avg {b["league_avg"]:.3f})')
        ctx['best_entry_v'][i + 1] = ns(label=b['label'], n=b['entries'], xg=v)
    cs = crossers(D, team)
    ctx['crosser'] = G({i + 1: f'{p} {int(r.crosses)} ({r.completed_pct:.0f}% completed)'
                        for i, (p, r) in enumerate(cs.head(5).iterrows())})
    sh = shooters(D, team)
    # {shooter[1]} = 'A. Bonny 0.83 (10 shots, xGOT 2.4, 2 goals)' - xG per 90, then season totals
    ctx['shooter'] = G({i + 1: f'{p} {r.xg_p90:.2f} ({int(r.shots)} shots, xGOT {r.xgot:.1f}, {int(r.goals)} goals)'
                        for i, (p, r) in enumerate(sh.head(5).iterrows())})
    cr_ = creators(D, team)
    # {creator[1]} = 'Carlos Augusto 0.24 (13 shot assists, 12 box entries, 2.06 xA)' - xA per 90, then season totals
    ctx['creator'] = G({i + 1: f'{p} {r.xa_p90:.2f} ({int(r.shot_assists)} shot assists, {int(r.box_entries)} box '
                               f'entries, {r.xa:.2f} xA)' for i, (p, r) in enumerate(cr_.head(5).iterrows())})
    dg = fit_xgot(D).attrs['diag']
    ctx['xgot'] = ns(n=dg['n'], auc=NV(dg['cv']['xGOT']['auc']), auc_pre=NV(dg['cv']['pre-shot xG']['auc']))
    return ctx


def finishing_chapter(ep, D, team, notes=None, xi_overrides=None):
    """Finishing chapter for report.write_report: league context, then QUESTIONS_FINISHING in SECTION_ORDER.
    notes: {'assessment': free text, 'league'|'Q1'..'Q7': markdown with {placeholders} - see finishing_note_context};
    a non-empty section note replaces that section's auto-generated findings."""
    from fmptool.gamemodel import report as gr
    if notes: notes = gr.fill_notes(notes, finishing_note_context(ep, D, team, xi_overrides))
    notes = notes or {}; ctx = gr._Ctx(); F = finishing_findings(ep, D, team)
    x = ep[ep.team == team]; name = gc.display_name(team); Q = QUESTIONS_FINISHING; tt = team_table(ep, D)
    logos = gr.team_logos(ep.team.unique())
    # build in page order: the first plotly figure built is the one that loads plotly.js
    sec = [('league', 'League context',
            gr._summary(F['league'], notes.get('league'))
            + gr._plotly(fig_finishing_profile(ep, D, team, logos=logos), ctx)
            + gr._details('All finishing metrics: value, league average, rank (1 = highest value)',
                          gr._table(with_rank(tt, team))))]
    body = {}
    body['Q6'] = (gr._widget(finishing_network_widget(D, team, xi_overrides=xi_overrides), ctx)
                  + gr._player_podium(pass_involvement(D, team), name,
                                      'Most involved in the final-third passing: passes made and received per 90 '
                                      'minutes (season total in brackets), ordered by made + received per 90; '
                                      'players with at least 270 league minutes'))
    body['Q1'] = (gr._plotly(fig_box_vs_shot(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_box_entry_map(D, team), ctx)
                  + gr._plotly(fig_side_xg(D, team), ctx))
    body['Q2'] = (gr._plotly(fig_creation(D, team), ctx)
                  + gr._plotly(fig_shot_map(D, team), ctx)
                  + gr._details('Shot creation: team vs league average team',
                                gr._table(creation_table(D, team), digits=2)))
    body['Q3'] = gr._table(_side_display(D, team), 'Box entries by side and method: team vs league (xG within '
                                                   '10 s per 100 entries)')
    body['Q4'] = (gr._plotly(fig_cross_map(D, team), ctx)
                  + gr._plotly(fig_crosses_league(ep, D, team, logos=logos), ctx)
                  + gr._table(crossers(D, team), 'Crossers (≥ 5 open-play crosses)'))
    q5 = ['shots_pm', 'xg_per_shot', 'big_chance_pct', 'on_target_pct', 'xg_pm', 'xgot_pm', 'goals_pm',
          'xgot_minus_xg_pm', 'goals_minus_xgot_pm']
    body['Q5'] = (gr._plotly(fig_volume_vs_quality(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_xg_chain(ep, D, team), ctx)
                  + gr._plotly(fig_goal_mouth(D, team), ctx)
                  + gr._table(with_rank(tt[q5], team), 'Shot quality, placement and finishing vs the league', digits=2))
    body['Q7'] = (_shooter_podium(shooters(D, team), name, 'Shooters in settled attacks: xG and goals per 90 '
                                                           '(season total in brackets); players with ≥ 270 minutes')
                  + gr._plotly(fig_shooters(D, team), ctx)
                  + _creator_podium(creators(D, team), name, 'Chance creators in settled attacks: xA and box entries '
                                                             'per 90 (season total in brackets); players with ≥ 270 '
                                                             'minutes')
                  + gr._plotly(fig_creators(D, team), ctx)
                  + gr._details('Players: shooting (≥ 270 min)', gr._table(shooters(D, team), digits=2))
                  + gr._details('Players: chance creation (≥ 270 min)', gr._table(creators(D, team), digits=2)))
    sec += [(k, Q[k], gr._summary(F[k], notes.get(k)) + body[k]) for k in SECTION_ORDER]
    return dict(id='finishing', title='Finishing', sections=sec, ctx=ctx, intro=FINISHING_METHOD,
                assessment=notes.get('assessment'))
