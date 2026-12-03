"""Core of the game-model pipeline: event prep, game state, possessions/sequences, carries,
phase tagging, xG proxy, PPDA. Team-agnostic: every team's own events are in its own attacking
frame (left->right), so the same functions give league context for any TEAM.

Assumptions (agreed in Step 1) are constants below - change them here, nowhere else."""
from __future__ import annotations
import json, os, re
import numpy as np, pandas as pd
from fmptool.common import io as gm_io

# ---------------- parameters ----------------
THIRD1, THIRD2 = 100 / 3, 200 / 3
LANE_EDGES = [0, 21.1, 36.8, 63.2, 78.9, 100.0001]
LANES = ['R wing', 'R half-space', 'Centre', 'L half-space', 'L wing']   # Opta y=0 is the right touchline
PITCH_X, PITCH_Y = 105.0, 68.0
CARRY_MIN_M, CARRY_MAX_S = 5.0, 10.0
ATT_TRANS_S = 10.0
PROG_FRAC, PROG_MIN_M = 0.25, 5.0

TOUCH = {1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 41, 42, 49, 50, 51, 52, 54, 59, 61, 74}
STOP = {2, 4, 5, 6, 16, 27, 30, 32, 68}
SHOTS = {13, 14, 15, 16}
KEEPER_START = {10, 11, 52, 54, 59}
OWN_GAIN = {3, 7, 8, 42, 49, 61}          # same-player events a carry can start from
CORE_QUALS = ['long_ball', 'cross', 'head_pass', 'through_ball', 'free_kick', 'corner', 'throw_in', 'goal_kick',
              'gk_throw', 'chipped', 'launch', 'switch', 'kick_off', 'end_x', 'end_y', 'length', 'penalty',
              'own_goal', 'head', 'big_chance', 'fast_break', 'set_piece', 'from_corner', 'direct_fk',
              'throw_in_set_piece', 'second_yellow', 'red', 'def_duel',
              'pull_back', 'blocked', 'goal_mouth_y', 'goal_mouth_z']    # finishing: Opta cut-back flag, xGOT

# ---------------- season label used in every figure title ----------------
SEASON_LABEL = None          # e.g. 'Serie A 2026/27'; set by build_all() or set_season()

def season_text(season):
    """'2026-2027' / '2026/2027' / '2026/27' -> '2026/27'."""
    m = re.match(r'^\s*(\d{4})\D+(\d{2,4})\s*$', str(season))
    return f'{m.group(1)}/{m.group(2)[-2:]}' if m else str(season)

def set_season(season, competition=None):
    """Set the label used in all figure titles, e.g. set_season(SEASON) or set_season('2026-2027', 'Serie A')."""
    global SEASON_LABEL
    comp = (
        competition
        if competition is not None
        else (SEASON_LABEL.rsplit(' ', 1)[0] if SEASON_LABEL and ' ' in SEASON_LABEL else '')
    )
    SEASON_LABEL = f'{comp} {season_text(season)}'.strip()
    return SEASON_LABEL

def titled(text, sep=' · '):
    """Append the season label to a figure title."""
    return f'{text}{sep}{SEASON_LABEL}' if SEASON_LABEL else text

# ---------------- display names (titles, legends, labels) ----------------
TEAM_NAMES = {}              # data name -> display name, e.g. {'Internazionale': 'Inter Milan'}

def set_team_name(team, name):
    """Display `team` (its name in the data) as `name` in every figure, e.g. set_team_name(TEAM, TEAM_NAME)."""
    TEAM_NAMES[team] = name
    return name

def display_name(team):
    return TEAM_NAMES.get(team, team)

def lane(y): return pd.Categorical.from_codes(np.clip(np.digitize(y, LANE_EDGES) - 1, 0, 4), LANES)
def third(x): return pd.Categorical.from_codes(np.digitize(x, [THIRD1, THIRD2]), ['own', 'middle', 'final'])
def dist_m(x0, y0, x1, y1): return np.hypot((x1 - x0) * PITCH_X / 100, (y1 - y0) * PITCH_Y / 100)
def goal_dist(x, y): return dist_m(x, y, 100, 50)
def is_progressive(x0, y0, x1, y1):
    d0, d1 = goal_dist(x0, y0), goal_dist(x1, y1)
    return ((d0 - d1) >= PROG_FRAC * d0) & ((d0 - d1) >= PROG_MIN_M)
def state_label(gd): return pd.Categorical.from_codes(np.sign(gd).astype(int) + 1, ['losing', 'drawing', 'winning'])

# ---------------- 1. event prep ----------------
def prepare_events(events, matches):
    """Clean, add qualifier columns, team/opponent, running score (gd) and man difference per event."""
    e = gm_io.clean_events(events)
    e = e[e.periodId.isin([1, 2])].reset_index(drop=True)
    e = gm_io.add_qualifier_columns(e, CORE_QUALS).drop(
        columns=['_q', 'qualifier', 'extra', 'lastModified', 'timeStamp']
    )
    m = matches.set_index('match_id')
    e['is_home'] = e.contestantId.values == m.home_id.reindex(e.match_id).values
    e['team'] = np.where(e.is_home, m.home.reindex(e.match_id).values, m.away.reindex(e.match_id).values)
    e['opp'] = np.where(e.is_home, m.away.reindex(e.match_id).values, m.home.reindex(e.match_id).values)
    e['mcode'] = pd.factorize(e.match_id)[0]
    e['grp'] = e.mcode * 2 + (e.periodId - 1)
    # running score before each event (file order is chronological)
    goal = e.typeId == 16
    home_goal = goal & (e.is_home ^ e.q_own_goal); away_goal = goal & ~(e.is_home ^ e.q_own_goal)
    hg = home_goal.groupby(e.mcode).cumsum() - home_goal; ag = away_goal.groupby(e.mcode).cumsum() - away_goal
    e['gd'] = np.where(e.is_home, hg - ag, ag - hg)
    red = (e.typeId == 17) & (e.q_red | e.q_second_yellow) & e.playerId.notna()
    hr = (red & e.is_home).groupby(e.mcode).cumsum(); ar = (red & ~e.is_home).groupby(e.mcode).cumsum()
    e['men_diff'] = np.where(e.is_home, ar - hr, hr - ar)      # >0 = playing with more men
    e['tsec'] = (e.ts - e.ts.min()).dt.total_seconds()           # season-wide seconds, for window maths
    e['minute'] = e.timeMin + 1
    e['clock'] = e.timeMin.astype(str) + ':' + e.timeSec.astype(str).str.zfill(2)
    # keepers: anyone with a keeper-only event in that match
    gk = e[e.typeId.isin([11, 41, 52, 54, 59]) | e.q_goal_kick | e.q_gk_throw][
        ['match_id', 'playerId']
    ].drop_duplicates()
    e['is_gk'] = pd.MultiIndex.from_frame(e[['match_id', 'playerId']]).isin(pd.MultiIndex.from_frame(gk))
    return e

def minutes_by_state(e):
    """Minutes each team spent losing/drawing/winning (clock based, per match-period)."""
    rows = []
    for (mid, per), g in e.groupby(['match_id', 'periodId'], sort=False):
        t = g.t.values; dur = np.diff(np.r_[t, t[-1]]).clip(0, 120)
        for home in (True, False):
            gd = g.gd.values * np.where(g.is_home.values == home, 1, -1)
            team = g.team.values[g.is_home.values == home][0]
            for s, lab in ((-1, 'losing'), (0, 'drawing'), (1, 'winning')):
                rows.append((team, lab, dur[np.sign(gd) == s].sum() / 60))
    return pd.DataFrame(rows, columns=['team', 'state', 'minutes']).groupby(['team', 'state']).minutes.sum().unstack()

# ---------------- 2. possessions & sequences ----------------
def build_sequences(e):
    """Adds poss_id / seq_id / poss_team to on-ball events. Returns (touches, sequences).
    Possession changes only when the other side gains control (completed pass, take-on, shot, keeper
    claim, set-piece restart, or two consecutive on-ball events). Sequences = possessions split at stoppages."""
    stop = e.typeId.isin(list(STOP)); sc_all = stop.cumsum()
    t = e[e.typeId.isin(list(TOUCH))].copy()
    t['sc'] = (sc_all - stop.astype(int))[t.index]             # stoppages strictly before this event
    t['setp'] = (t.typeId == 1) & (t.q_free_kick | t.q_corner | t.q_throw_in | t.q_goal_kick | t.q_kick_off)
    team = t.contestantId.values; grp = t.grp.values
    ctrl = (
        ((t.typeId == 1) & (t.outcome == 1))
        | t.typeId.isin([3, 11, 52])
        | (t.typeId.isin(list(SHOTS)) & ~t.q_own_goal)
        | t.setp
    ).values
    newrun = np.r_[True, (team[1:] != team[:-1]) | (grp[1:] != grp[:-1])]
    run = np.cumsum(newrun) - 1; rl = np.bincount(run)[run]
    samegrp_prev = np.r_[False, grp[1:] == grp[:-1]]
    absorb = (rl == 1) & ~ctrl & samegrp_prev
    pteam = team.copy(); pteam[absorb] = np.r_[team[:1], team[:-1]][absorb]
    newposs = np.r_[True, (pteam[1:] != pteam[:-1]) | (grp[1:] != grp[:-1])]
    sc = t.sc.values
    newseq = newposs | np.r_[True, sc[1:] != sc[:-1]] | (t.setp.values & (team == pteam))
    t['poss_team_id'] = pteam; t['own'] = team == pteam
    t['poss_id'] = np.cumsum(newposs) - 1; t['seq_id'] = np.cumsum(newseq) - 1
    t['regain_start'] = newseq & newposs & ~np.r_[True, sc[1:] != sc[:-1]] & samegrp_prev & ~t.setp.values
    # ---- sequence table (first/last own-team touch)
    o = t[t.own]
    f = o.groupby('seq_id').head(1).set_index('seq_id')
    l = o.groupby('seq_id').tail(1).set_index('seq_id')  # NOT .first()/.last(): those skip nulls
    s = pd.DataFrame(
        {
            'poss_id': f.poss_id,
            'match_id': f.match_id,
            'grp': f.grp,
            'periodId': f.periodId,
            'team': f.team,
            'opp': f.opp,
            'is_home': f.is_home,
            'gd': f.gd,
            'men_diff': f.men_diff,
            'minute': f.minute,
            'clock': f.clock,
            't0': f.tsec,
            't1': l.tsec,
            'x0': f.x,
            'y0': f.y,
            'first_type': f.typeId,
            'last_type': l.typeId,
            'last_outcome': l.outcome,
            'n_touch': o.groupby('seq_id').size(),
            'n_pass': o[o.typeId == 1].groupby('seq_id').size().reindex(f.index).fillna(0).astype(int),
            'regain_start': t.groupby('seq_id').regain_start.first().reindex(f.index),
        }
    )
    st = np.select([f.q_goal_kick, f.q_corner, f.q_throw_in, f.q_kick_off, f.q_free_kick | f.q_direct_fk, f.q_penalty,
                    f.typeId.isin(list(KEEPER_START)), s.regain_start],
                   ['goal_kick', 'corner', 'throw_in', 'kick_off', 'free_kick', 'penalty', 'keeper', 'regain'], 'other')
    s['start_type'] = st
    # set-piece sequences excluded from the seven phases (Step 1 decision 2)
    box_end = (f.q_end_x >= 83) & f.q_end_y.between(21.1, 78.9)
    s['set_piece'] = (
        (st == 'corner') | (st == 'penalty') | ((st == 'free_kick') & (f.x >= THIRD2)) | ((st == 'throw_in') & box_end)
    )
    # how the sequence ended
    nxt_grp = s.grp.shift(-1)
    nxt_team = s.team.shift(-1)
    nxt_regain = s.regain_start.astype(float).shift(-1).fillna(0).astype(bool)
    s['end_type'] = np.select([s.last_type.isin(list(SHOTS)), nxt_grp != s.grp, (nxt_team != s.team) & nxt_regain,
                               nxt_team != s.team], ['shot', 'period_end', 'turnover', 'stop_lost'], 'stop_kept')
    s['dur'] = s.t1 - s.t0
    t = t.join(s[['start_type', 'set_piece', 't0']].rename(columns={'t0': 'seq_t0'}), on='seq_id')
    t['set_piece'] = t.set_piece.fillna(False).astype(bool)
    t['transition'] = (t.start_type == 'regain') & (t.tsec - t.seq_t0 <= ATT_TRANS_S)
    t['phase'] = np.select([~t.own, t.set_piece, t.transition, t.x < THIRD1, t.x < THIRD2],
                           ['opp_touch', 'set_piece', 'att_transition', 'build_up', 'progression'], 'finishing')
    return t, s

# ---------------- 3. carries ----------------
def build_carries(t, min_m=CARRY_MIN_M, max_s=CARRY_MAX_S):
    """Carries derived from consecutive own-team touches inside a sequence (no carry events in Opta).
    Start = end point of the pass received, or the player's own regain / take-on location."""
    o = t[t.own]
    p = o.groupby('seq_id')[['playerId', 'typeId', 'outcome', 'x', 'y', 'q_end_x', 'q_end_y', 'tsec']].shift(1)
    recv = (p.typeId == 1) & (p.outcome == 1) & (p.playerId != o.playerId)
    own = (p.playerId == o.playerId) & p.typeId.isin(list(OWN_GAIN)) & (p.outcome == 1)
    sx = np.where(recv, p.q_end_x, p.x); sy = np.where(recv, p.q_end_y, p.y)
    d = dist_m(sx, sy, o.x, o.y); dt = o.tsec - p.tsec
    ok = (recv | own) & (d >= min_m) & (dt > 0) & (dt <= max_s) & ~o.is_gk
    c = o.loc[
        ok,
        [
            'match_id',
            'grp',
            'seq_id',
            'poss_id',
            'team',
            'opp',
            'playerId',
            'playerName',
            'gd',
            'minute',
            'clock',
            'phase',
            'transition',
        ],
    ].copy()
    c['x'] = sx[ok]; c['y'] = sy[ok]; c['end_x'] = o.x[ok]; c['end_y'] = o.y[ok]; c['dist'] = d[ok]; c['dt'] = dt[ok]
    c['tsec'] = p.tsec[ok]; c['after_pass'] = recv[ok]; c['next_type'] = o.typeId[ok]
    c['progressive'] = is_progressive(c.x, c.y, c.end_x, c.end_y)
    c['phase'] = np.select(
        [c.transition, c.x < THIRD1, c.x < THIRD2], ['att_transition', 'build_up', 'progression'], 'finishing'
    )
    c.loc[t.set_piece.reindex(c.index).values, 'phase'] = 'set_piece'
    return c

# ---------------- 4. xG proxy ----------------
def fit_xg(e, big_chance=True, iters=30):
    """Logistic xG fitted on all league shots (no freeze frames!). Penalties get the league conversion rate."""
    s = e[e.typeId.isin(list(SHOTS)) & ~e.q_own_goal].copy()
    dx = (100 - s.x) * PITCH_X / 100; dy = (s.y - 50) * PITCH_Y / 100
    s['dist'] = np.hypot(dx, dy)
    s['angle'] = np.arctan2(7.32 * dx, dx ** 2 + dy ** 2 - 3.66 ** 2) % np.pi
    feats = ['dist', 'angle', 'q_head', 'q_direct_fk', 'q_fast_break', 'sp'] + (['q_big_chance'] if big_chance else [])
    s['sp'] = s.q_set_piece | s.q_from_corner | s.q_throw_in_set_piece
    op = s[~s.q_penalty]
    X = np.c_[np.ones(len(op)), op[feats].astype(float).values, np.log(op.dist.clip(lower=1)).values]
    y = (op.typeId == 16).astype(float).values
    mu, sd = X.mean(0), X.std(0); mu[0], sd[0] = 0, 1; Z = (X - mu) / sd; b = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ b)); W = p * (1 - p)
        b += np.linalg.solve(Z.T @ (Z * W[:, None]) + 1e-6 * np.eye(len(b)), Z.T @ (y - p))
    s['xg'] = (s[s.q_penalty].typeId == 16).mean() if s.q_penalty.any() else 0.76
    s.loc[op.index, 'xg'] = 1 / (1 + np.exp(-Z @ b))
    s['goal'] = s.typeId == 16
    return s

# ---------------- 5. pressing context ----------------
def def_actions(e):
    """Defensive actions for PPDA / pressure proxy, with coordinates in the DEFENDING team's frame."""
    d = e[e.typeId.isin([7, 8, 45, 83, 74]) | ((e.typeId == 4) & (e.outcome == 0))]
    return d

def ppda_table(e, zone_x=40.0):
    """PPDA per team-match: opponent passes in their own 60% / defensive actions (tackle, interception,
    challenge, foul) in the same zone (defender frame x >= zone_x)."""
    p = e[(e.typeId == 1) & (e.x <= 100 - zone_x)].groupby(['match_id', 'opp']).size().rename('opp_passes')
    d = (
        e[(e.typeId.isin([7, 8, 45]) | ((e.typeId == 4) & (e.outcome == 0))) & (e.x >= zone_x)]
        .groupby(['match_id', 'team'])
        .size()
        .rename('def_actions')
    )
    out = pd.concat([p.rename_axis(['match_id', 'team']), d], axis=1).fillna(0).reset_index()
    out['ppda'] = out.opp_passes / out.def_actions.clip(lower=1)
    return out

def sum_in_windows(ev_key, ev_t, q_key, q_t0, q_t1, w=None):
    """For each query (key, t0, t1): number (or sum of w) of events with same key and t0 <= t < t1. Vectorised."""
    K = 1e9; a = np.asarray(ev_key, float) * K + np.asarray(ev_t, float); o = np.argsort(a); a = a[o]
    cw = np.r_[0, np.cumsum(np.ones(len(a)) if w is None else np.asarray(w, float)[o])]
    qk = np.asarray(q_key, float) * K
    return (
        cw[np.searchsorted(a, qk + np.asarray(q_t1, float), 'left')]
        - cw[np.searchsorted(a, qk + np.asarray(q_t0, float), 'left')]
    )

def lineups(raw_events, matches):
    """Starting XI + bench per match from the team set-up event (type 34): position group and formation slot."""
    POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD', 5: 'SUB'}; rows = []
    for mid, cid, q in raw_events.loc[raw_events.typeId == 34, ['match_id', 'contestantId', 'qualifier']].itertuples(
        index=False
    ):
        d = {int(x['qualifierId']): x['value'] for x in q}
        ids = d[30].split(', '); pos = d[44].split(', '); slot = d[131].split(', ')
        rows += [(mid, cid, i, POS[int(p)], int(sl)) for i, p, sl in zip(ids, pos, slot)]
    return pd.DataFrame(rows, columns=['match_id', 'contestantId', 'playerId', 'pos', 'slot'])

def match_labels(matches, team):
    """match_id -> 'YYYY-MM-DD Opponent (H/A)' for video look-up."""
    m = matches[(matches.home == team) | (matches.away == team)]
    return pd.Series(
        np.where(m.home == team, m.date + ' ' + m.away + ' (H)', m.date + ' ' + m.home + ' (A)'), index=m.match_id
    )

def league_rank(series, team, ascending=False):
    """Rank (1 = highest unless ascending) and percentile of TEAM within a per-team Series."""
    r = series.rank(ascending=ascending, method='min')
    return int(r[team]), float((series < series[team]).mean() * 100)

# ---------------- formation slots -> positional roles ----------------
_GROUP = {'1': 'GK', '2': 'DEF', '3': 'MID', '4': 'FWD', '5': 'SUB'}

def formation_slots(raw):
    """Formation id and formation slot (1-11, 0 = not on the pitch) of the acting player for every raw event. Line-up
    (34) sets slots; formation change (40) reassigns them; player on (19) takes the slot in q145; player off (18)
    leaves. Returns (per-event table keyed by event id, slot table with the Opta position group of each formation slot).
    """
    mids, cids, tys, pids, qs = (raw[c].values for c in ('match_id', 'contestantId', 'typeId', 'playerId', 'qualifier'))
    form = np.full(len(raw), None, object); slot = np.zeros(len(raw), int); state, rows = {}, []
    for i in range(len(raw)):
        t = tys[i]; k = (mids[i], cids[i])
        if t in (34, 40):
            d = {int(x['qualifierId']): x['value'] for x in qs[i]}
            ps = d[30].split(', '); sl = [int(v) for v in d[131].split(', ')]; gp = d[44].split(', ')
            state[k] = [d[130], {p: s for p, s in zip(ps, sl) if s > 0}]
            rows += [(d[130], s, _GROUP.get(g, g)) for s, g in zip(sl, gp) if s > 0]
        elif t == 19 and k in state:
            d = {int(x['qualifierId']): x['value'] for x in qs[i]}
            if d.get(145): state[k][1][pids[i]] = int(d[145])
        elif t == 18 and k in state:
            state[k][1].pop(pids[i], None)
        if k in state and pids[i] is not None:
            form[i] = state[k][0]; slot[i] = state[k][1].get(pids[i], 0)
    return pd.DataFrame({'id': raw.id.values, 'formation': form, 'slot': slot}), pd.DataFrame(
        rows, columns=['formation', 'slot', 'group']
    )

def _name_line(slots, group, n_def):
    """Role names for the slots of one line (DataFrame indexed by slot with avg x, y), left = high y in Opta."""
    s = slots.sort_values('y', ascending=False); k = len(s); names = {}
    side = lambda y: 'left' if y > 50 else 'right'
    if group == 'GK': return {i: 'goalkeeper' for i in s.index}
    if group == 'DEF':
        lab = {
            1: ['centre-back'],
            2: ['left centre-back', 'right centre-back'],
            3: ['left centre-back', 'centre-back', 'right centre-back'],
            4: ['left-back', 'left centre-back', 'right centre-back', 'right-back'],
            5: ['left wing-back', 'left centre-back', 'centre-back', 'right centre-back', 'right wing-back'],
        }.get(k)
        return dict(zip(s.index, lab)) if lab else {i: 'defender' for i in s.index}
    if group == 'FWD':
        for j, (i, r) in enumerate(s.iterrows()):
            sd = (
                ('left' if j == 0 else 'right') if k == 2 else side(r.y)
            )  # two forwards: by order, not by absolute side
            wide = abs(r.y - 50) > 25
            names[i] = (
                'striker'
                if k == 1 or (k == 3 and j == 1)
                else f'{sd} winger' if wide else f'{sd} striker' if k == 2 else f'{sd} forward'
            )
        return _dedupe(names, s)
    # midfield: wide players first, then the central ones by depth (x) and side (y)
    wide = s[(s.y - 50).abs() > 22]; cen = s.drop(wide.index)
    for i, r in wide.iterrows():
        names[i] = (
            f'{side(r.y)} wing-back' if n_def == 3 else f'{side(r.y)} winger' if r.x > 58 else f'{side(r.y)} midfielder'
        )
    rest = []
    for i, r in cen.iterrows():
        others = cen.drop(i).x.mean() if len(cen) > 1 else r.x
        if r.x > others + 6:names[i] = 'attacking midfielder'
        elif r.x < others - 4:names[i] = 'defensive midfielder'
        else: rest.append(i)
    rest = cen.loc[rest].sort_values('y', ascending=False)
    lab = {
        1: ['central midfielder'],
        2: ['left central midfielder', 'right central midfielder'],
        3: ['left central midfielder', 'central midfielder', 'right central midfielder'],
    }.get(len(rest), [f'{side(y)} central midfielder' for y in rest.y])
    names.update(dict(zip(rest.index, lab)))
    return _dedupe(names, s)

def _dedupe(names, s):
    """Two slots of one line with the same name (e.g. two defensive midfielders) -> 'left ...' / 'right ...' by their
    order across the pitch."""
    out = dict(names)
    for nm in set(names.values()):
        same = [i for i in s.index if names.get(i) == nm]               # s is sorted left -> right
        if len(same) > 1:
            base = nm.replace('left ', '').replace('right ', '')
            tags = (
                ['left', 'right']
                if len(same) == 2
                else (
                    ['left', 'centre', 'right'][: len(same)]
                    if len(same) == 3
                    else [str(j + 1) for j in range(len(same))]
                )
            )
            for i, tg in zip(same, tags): out[i] = f'{tg} {base}'
    return out

def slot_roles(e, slot_groups):
    """Role name for every (formation, slot), learnt from the whole league: Opta position group of the slot + where its
    players actually are on the ball (average x / y in their own attacking frame). E.g. Inter's 3-5-2 (id 12): slot 4 =
    left centre-back."""
    on = e[e.typeId.isin(list(TOUCH)) & (e.slot > 0)]
    pos = on.groupby(['formation', 'slot'])[['x', 'y']].mean()
    grp = slot_groups.groupby(['formation', 'slot']).group.agg(lambda v: v.mode().iat[0])
    pos = pos.join(grp, how='inner'); out = {}
    for f, fp in pos.groupby(level=0):
        fp = fp.droplevel(0); n_def = (fp.group == 'DEF').sum()
        for g, lp in fp.groupby('group'):
            for s, nm in _name_line(lp, g, n_def).items(): out[(f, s)] = nm
    for f in {k[0] for k in out}:                                    # make names unique inside a formation
        seen = {}
        for k in sorted(k for k in out if k[0] == f):
            seen[out[k]] = seen.get(out[k], 0) + 1
            if seen[out[k]] > 1: out[k] = f'{out[k]} ({k[1]})'
    return out

# Frozen role names: once a (formation, slot) has been named it keeps that name, so adding game weeks cannot rename
# positions (e.g. the two strikers of a front two swapping 'left' / 'right' when league averages move). New
# (formation, slot) pairs are named from the data and added to the file. Set ROLE_NAMES_FILE = None to re-learn
# everything; delete or edit the JSON to rename.
ROLE_NAMES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'role_names.json')


def freeze_roles(learnt, path=None):
    """Learnt {(formation, slot): name} -> the same keys with frozen names where the file has them; pairs not yet in
    the file keep the learnt name (made unique inside the formation) and are appended to the file."""
    path = ROLE_NAMES_FILE if path is None else path
    if not path:
        return learnt
    frozen = {}
    if os.path.exists(path):
        raw = json.load(open(path, encoding='utf-8'))
        frozen = {(k.split('|')[0], int(k.split('|')[1])): v for k, v in raw.items()}
    out, new = {}, {}
    for k, nm in sorted(learnt.items()):
        if k in frozen:
            out[k] = frozen[k]
            continue
        taken = {v for (f, _), v in {**frozen, **new}.items() if f == k[0]}
        new[k] = out[k] = nm if nm not in taken else f'{nm} ({k[1]})'
    if new:
        frozen.update(new)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump({f'{f}|{sl}': v for (f, sl), v in sorted(frozen.items(), key=lambda kv: (kv[0][0], kv[0][1]))},
                      fh, ensure_ascii=False, indent=1)
    return out


def add_roles(e, raw):
    """Adds formation, slot and role (positional role at the time of the event) to the prepared events. Role names
    come from the frozen list in ROLE_NAMES_FILE when present (see freeze_roles)."""
    fs, groups = formation_slots(raw)
    e = e.merge(fs, on='id', how='left'); e['slot'] = e.slot.fillna(0).astype(int)
    roles = freeze_roles(slot_roles(e, groups))
    e['role'] = [roles.get((f, s)) if s > 0 else None for f, s in zip(e.formation, e.slot)]
    return e, roles

def slot_segments(raw, roles):
    """Who played where, for how long: one row per (match, team, player, formation, slot) stint, in played seconds
    (first-half stoppage time counted, the second half continues from the end of the first). Built from line-ups (34),
    formation changes (40), player on (19, slot in q145) and player off (18)."""
    r = raw[
        (raw.typeId.isin([34, 40, 18, 19]) | raw.periodId.isin([1, 2])) & ~raw.typeId.isin([43, 84])
    ]  # deleted events carry bogus clocks
    clock = (r.timeMin * 60 + r.timeSec)
    p1_end = clock[r.periodId == 1].groupby(r.match_id[r.periodId == 1]).max()
    p2_end = clock[r.periodId == 2].groupby(r.match_id[r.periodId == 2]).max()
    def played(mid, per, t):
        if per == 1: return t
        if per == 2: return p1_end.get(mid, 2700) + max(0, t - 2700)
        return 0                                                    # pre-match line-up
    ch = r[r.typeId.isin([34, 40, 18, 19])]
    rows, state = [], {}
    for mid, cid, ty, per, t, pid, q in zip(
        ch.match_id, ch.contestantId, ch.typeId, ch.periodId, clock[ch.index], ch.playerId, ch.qualifier
    ):
        k = (mid, cid); now = played(mid, per, t); st = state.get(k)
        if st is not None and ty in (40, 18, 19):                  # close the current stints
            for p, s in st['slots'].items(): rows.append((mid, cid, p, st['form'], s, now - st['since'][p]))
            st['since'] = {p: now for p in st['slots']}
        if ty in (34, 40):
            d = {int(x['qualifierId']): x['value'] for x in q}
            slots = {p: int(s) for p, s in zip(d[30].split(', '), d[131].split(', ')) if int(s) > 0}
            starters = (
                set(slots) if ty == 34 else (st or {}).get('starters', set())
            )  # keep the kick-off XI across formation changes
            state[k] = {'form': d[130], 'slots': slots, 'since': {p: now for p in slots}, 'starters': starters}
        elif ty == 19 and st is not None:
            d = {int(x['qualifierId']): x['value'] for x in q}
            if d.get(145): st['slots'][pid] = int(d[145]); st['since'][pid] = now
        elif ty == 18 and st is not None:
            st['slots'].pop(pid, None); st['since'].pop(pid, None)
    for (mid, cid), st in state.items():                             # final whistle
        end = p1_end.get(mid, 2700) + max(0, p2_end.get(mid, 5400) - 2700)
        for p, s in st['slots'].items(): rows.append((mid, cid, p, st['form'], s, end - st['since'][p]))
    seg = pd.DataFrame(rows, columns=['match_id', 'contestantId', 'playerId', 'formation', 'slot', 'sec'])
    seg = seg[seg.sec > 0].copy()
    seg['role'] = [roles.get((f, s)) for f, s in zip(seg.formation, seg.slot)]
    starters = {(mid, cid): st.get('starters', set()) for (mid, cid), st in state.items()}
    seg['starter'] = [p in starters.get((m, c), ()) for m, c, p in zip(seg.match_id, seg.contestantId, seg.playerId)]
    return seg

def build_all(season_dir):
    ev, ms = gm_io.load_season(season_dir)
    set_season(ms.season.iloc[0], ms.competition.iloc[0])  # e.g. 'Serie A 2026/27', taken from the data in season_dir
    e = prepare_events(ev, ms); e, roles = add_roles(e, ev); t, s = build_sequences(e); c = build_carries(t)
    seg = slot_segments(ev, roles)
    names = e[['playerId', 'playerName']].dropna().drop_duplicates('playerId').set_index('playerId').playerName
    tm = (
        pd.concat(
            [
                ms[['home_id', 'home']].set_axis(['id', 'team'], axis=1),
                ms[['away_id', 'away']].set_axis(['id', 'team'], axis=1),
            ]
        )
        .drop_duplicates('id')
        .set_index('id')
        .team
    )
    seg['player'] = seg.playerId.map(names); seg['team'] = seg.contestantId.map(tm)
    return dict(
        e=e,
        matches=ms,
        touches=t,
        seqs=s,
        carries=c,
        shots=fit_xg(e),
        lineups=lineups(ev, ms),
        roles=roles,
        segments=seg,
    )
