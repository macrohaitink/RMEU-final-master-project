"""Part 2 - attacking transition: the first 10 s after an open-play regain. Metrics for any TEAM, league context,
plotly figures, transition passing network and the report chapter (one chapter filling part 2: its sections become the
2.x subsections, see gr.REPORT_STRUCTURE). Same conventions as finishing; every team attacks left -> right.

Assumptions (draft, 30 Nov 2026):
- Transition = a possession sequence that starts with an open-play regain (seqs.start_type == 'regain', no set piece),
  followed for gc.ATT_TRANS_S = 10 s from the start of the sequence (touches.phase == 'att_transition'). After 10 s
  the same sequence belongs to build-up / progression / finishing (part 1), so nothing is counted twice: a shot at 12 s
  is a finishing shot and the transition outcome is 'kept (settled attack)'.
- Keeper claims / catches start a 'keeper' sequence, not a regain, so they are not transitions (core definition).
- Regain type = Opta type of the team's first own touch: tackle (7), interception (8, blocked pass 74), keeper (the
  first touch is the goalkeeper's), otherwise recovery = loose ball / misplaced pass (ball recovery 49, ball touch 61,
  clearance 12, or a first-time pass / take-on after an opponent's misplaced pass - Opta logs no interception then).
- First action = the first own pass or derived carry in the window; forward = progressive (>= 25% and >= 5 m closer
  to goal, gc.is_progressive), otherwise 'secure (not progressive)'.
- Final third / box reached = an own touch there, or a completed pass / carry ending there, within the window."""
from __future__ import annotations
import types
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc
from fmptool.gamemodel import buildup as bu
from fmptool.gamemodel import progression as pg
from fmptool.gamemodel import finishing as fn

C, ROLE_ABBR = bu.C, bu.ROLE_ABBR
_layout, _in_box = pg._layout, pg._in_box
WINDOW_S = gc.ATT_TRANS_S          # 10 s, the same window that part 1 leaves out
FAST_S = 5.0                       # 'metres gained in the first 5 s'
M_PER_X = gc.PITCH_X / 100         # Opta x unit -> metres
STATES = fn.STATES
THIRDS = ['own', 'middle', 'final']
TYPE_ORDER = ['tackle', 'interception', 'recovery', 'keeper']
TYPE_LABEL = {'tackle': 'tackle', 'interception': 'interception', 'recovery': 'loose ball / misplaced pass',
              'keeper': 'keeper'}
TYPE_COL = dict(zip(TYPE_ORDER, [C['red'], C['blue'], C['aqua'], C['grey']]))
FIRST_ORDER = ['forward pass', 'forward carry', 'secure (not progressive)', 'no pass or carry']
FIRST_COL = dict(zip(FIRST_ORDER, [C['blue'], C['aqua'], '#9fbfe8', '#c3c2b7']))
OUT_ORDER = ['shot', 'kept (settled attack)', 'set piece won', 'stoppage', 'lost']
OUT_COL = dict(zip(OUT_ORDER, ['#7b5ea7', '#9fbfe8', C['orange'], '#c3c2b7', C['red']]))
MIN_TYPE_N = 20                    # regain types / thirds with fewer team regains are shown but not ranked
_CACHE = {}


def _cached(name, D, fn_):
    hit = _CACHE.get(name)
    if hit is not None and hit[0] is D['touches']: return hit[1]
    out = fn_(); _CACHE[name] = (D['touches'], out); return out


def _rebind(f, **over):
    """Copy of a finishing function whose module-level names in `over` are replaced (e.g. finishing_shots ->
    transition_shots), so the finishing figures / tables are reused on transition data without editing finishing.
    Fails loudly if a replaced name is no longer used by the source function."""
    def names(code):                               # names used by the function and its nested functions
        out = set(code.co_names)
        for k in code.co_consts:
            if isinstance(k, types.CodeType): out |= names(k)
        return out
    used = names(f.__code__)
    for k in over:
        assert k in used, f'{f.__name__} no longer uses {k} (finishing changed?)'
    g = types.FunctionType(f.__code__, {**f.__globals__, **over}, f.__name__, f.__defaults__, f.__closure__)
    g.__kwdefaults__ = f.__kwdefaults__; g.__doc__ = f.__doc__
    return g


# ------------------------------------------------------------------ episodes (one row per regain)
def transition_episodes(D):
    """One row per open-play regain (every team, league context), indexed by seq_id. Columns: where / how the ball was
    won (x_reg, y_reg, third, regain_type, regain_player), first action (first, first_long), speed and depth (gain5_m,
    ft, box, sec_to_ft, sec_to_box), shots in the window (n_shots, xg, goals) and the outcome at 10 s (OUT_ORDER)."""
    def run():
        t, s, c = D['touches'], D['seqs'], D['carries']
        R = s[(s.start_type == 'regain') & ~s.set_piece.fillna(False).astype(bool)]
        o = t[t.own & t.seq_id.isin(R.index)]
        F = o.groupby('seq_id').head(1).set_index('seq_id').reindex(R.index)      # regaining touch
        w = o[(o.tsec - o.seq_t0) <= WINDOW_S]
        t_reg = F.tsec
        # points reached in the window: touches, completed pass ends, carry ends (time = when the ball got there)
        lok = (w.typeId == 1) & (w.outcome == 1)
        cw = c[c.transition & c.seq_id.isin(R.index)]
        cw = cw[cw.team.values == R.team.reindex(cw.seq_id).values]
        P = pd.concat([
            pd.DataFrame({'seq_id': w.seq_id, 'x': w.x, 'y': w.y, 'ts': w.tsec}),
            pd.DataFrame({'seq_id': w.seq_id[lok], 'x': w.q_end_x[lok], 'y': w.q_end_y[lok], 'ts': w.tsec[lok]}),
            pd.DataFrame({'seq_id': cw.seq_id, 'x': cw.end_x, 'y': cw.end_y, 'ts': cw.tsec + cw.dt}),
        ], ignore_index=True).dropna(subset=['x'])
        P['rel'] = P.ts - t_reg.reindex(P.seq_id).values
        first_t = lambda m: P[m].groupby('seq_id').rel.min().reindex(R.index)
        sec_ft, sec_box = first_t(P.x >= gc.THIRD2), first_t(_in_box(P.x, P.y))
        gain5 = (P[P.rel <= FAST_S].groupby('seq_id').x.max().reindex(R.index) - F.x).clip(lower=0) * M_PER_X
        # first action: first own pass or carry in the window
        pa = w[w.typeId == 1]
        A = pd.concat([
            pd.DataFrame({'seq_id': pa.seq_id, 'ts': pa.tsec, 'kind': 'pass',
                          'prog': gc.is_progressive(pa.x, pa.y, pa.q_end_x, pa.q_end_y),
                          'long': pa.q_long_ball.fillna(False).astype(bool), 'ok': pa.outcome == 1}),
            pd.DataFrame({'seq_id': cw.seq_id, 'ts': cw.tsec, 'kind': 'carry', 'prog': cw.progressive.astype(bool),
                          'long': False, 'ok': True}),
        ], ignore_index=True).sort_values(['seq_id', 'ts', 'kind'], kind='stable')
        A1 = A.groupby('seq_id').head(1).set_index('seq_id').reindex(R.index)
        first = np.select([A1.kind.isna(), A1.prog.fillna(False).astype(bool) & (A1.kind == 'pass'),
                           A1.prog.fillna(False).astype(bool)],
                          ['no pass or carry', 'forward pass', 'forward carry'], 'secure (not progressive)')
        ops = fn._open_play_shots(D); ws = ops[ops.t_phase == 'att_transition']
        gs = ws.groupby('t_seq_id')
        rt = np.select([F.is_gk.fillna(False).astype(bool), F.typeId == 7, F.typeId.isin([8, 74])],
                       ['keeper', 'tackle', 'interception'], 'recovery')
        ep = pd.DataFrame({
            'match_id': R.match_id, 'grp': R.grp, 'team': R.team, 'opp': R.opp, 'is_home': R.is_home, 'gd': R.gd,
            'men_diff': R.men_diff, 'minute': R.minute, 'clock': R.clock, 'periodId': R.periodId,
            'x_reg': F.x, 'y_reg': F.y, 'regain_type': rt, 'regain_player': F.playerName, 'regain_role': F.role,
            'first': first, 'first_long': A1.long.fillna(False).astype(bool) & (A1.kind == 'pass'),
            'first_ok': A1.ok.fillna(False).astype(bool), 'first_kind': A1.kind,
            'gain5_m': gain5.fillna(0), 'sec_to_ft': sec_ft, 'sec_to_box': sec_box,
            'n_shots': gs.size().reindex(R.index).fillna(0).astype(int), 'xg': gs.xg.sum().reindex(R.index).fillna(0),
            'goals': gs.goal.sum().reindex(R.index).fillna(0).astype(int), 'dur': R.dur,
        })
        ep['third'] = pd.Categorical(np.asarray(gc.third(ep.x_reg.fillna(50))), THIRDS)
        ep['ft'] = ep.sec_to_ft.notna(); ep['box'] = ep.sec_to_box.notna()
        ep['state'] = gc.state_label(ep.gd)
        nxt = s[['team', 'grp', 'set_piece']].shift(-1)
        sp_won = ((nxt.team == s.team) & (nxt.grp == s.grp) & nxt.set_piece.fillna(False).astype(bool))
        end = R.end_type
        ep['outcome'] = np.select(
            [ep.n_shots > 0, R.dur > WINDOW_S, end.isin(['turnover', 'stop_lost']),
             sp_won.reindex(R.index).fillna(False).astype(bool)],
            ['shot', 'kept (settled attack)', 'lost', 'set piece won'], 'stoppage')
        return ep[ep.x_reg.notna()]
    return _cached('episodes', D, run)


def outcome_mix(ep, by=None):
    if by is None: return (ep.outcome.value_counts(normalize=True) * 100).reindex(OUT_ORDER).fillna(0).round(1)
    g = ep.groupby(by, observed=True)
    m = g.outcome.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=OUT_ORDER, fill_value=0) * 100
    return m.assign(box=g.box.mean() * 100, xg_per_100=g.xg.mean() * 100, n=g.size()).round(1)


def transition_shots(D):
    """Open-play shots in the transition window (every team), with the same columns as fn.finishing_shots: how
    (action just before the shot), assist_player, side, on_target, xgot, state."""
    def run():
        ops = fn._open_play_shots(D)
        swap = lambda D_: ops.assign(t_phase=ops.t_phase.map({'att_transition': 'finishing'}).fillna('other'))
        # finishing_shots keeps t_phase == 'finishing': relabel the transition shots, keep the rest out; no cache
        f = _rebind(fn.finishing_shots, _open_play_shots=swap, _cached=lambda name, D_, g: g())
        out = f(D).assign(t_phase='att_transition')
        assert len(out) == (ops.t_phase == 'att_transition').sum(), 'transition shots: fn.finishing_shots changed?'
        return out
    return _cached('shots', D, run)


# finishing helpers re-pointed at the transition shots (titles fixed where they say 'settled attacks')
creation_table = _rebind(fn.creation_table, finishing_shots=transition_shots)
shooters = _rebind(fn.shooters, finishing_shots=transition_shots)
goal_sequences = _rebind(fn.goal_sequences, finishing_shots=transition_shots)


# ------------------------------------------------------------------ league table
EXP_X_BINS = np.arange(0, 101, 10)        # regain zones for the location-adjusted metrics: 10 depth bands x 5 lanes


def expected_by_location(ep, col):
    """Per regain: the league average of `col` (e.g. box, gain5_m) for regains won in the same zone (EXP_X_BINS x 5
    lanes) - what an average team would do from that spot. Team mean of (actual - expected) = above expected."""
    zone = (pd.cut(ep.x_reg, EXP_X_BINS, include_lowest=True).astype(str) + '|'
            + pd.Series(np.asarray(gc.lane(ep.y_reg)), index=ep.index).astype(str))
    return ep[col].astype(float).groupby(zone).transform('mean')


def team_table(ep, D):
    """League context table: one row per team."""
    nm = fn._matches_per_team(D).reindex(sorted(ep.team.unique())); g = ep.groupby('team')
    pct = lambda m: m.groupby(ep.team).mean() * 100
    out = pd.DataFrame({
        'regains_pm': g.size() / nm, 'regain_height': g.x_reg.mean(),
        **{f'regain_{k}_pct': pct(ep.third == k) for k in THIRDS},
        **{f'type_{k}_pct': pct(ep.regain_type == k) for k in TYPE_ORDER},
        'first_forward_pct': pct(ep['first'].isin(FIRST_ORDER[:2])),
        'first_fwd_pass_pct': pct(ep['first'] == 'forward pass'),
        'first_fwd_carry_pct': pct(ep['first'] == 'forward carry'),
        'first_secure_pct': pct(ep['first'] == 'secure (not progressive)'),
        'first_none_pct': pct(ep['first'] == 'no pass or carry'), 'first_long_pct': pct(ep.first_long),
        'gain5_m': g.gain5_m.mean(),
    })
    nf = ep[ep.third != 'final']
    out['ft_pct'] = nf.ft.groupby(nf.team).mean() * 100            # regains outside the final third only
    out['box_pct'] = pct(ep.box)
    out['sec_to_box'] = ep[ep.box].groupby('team').sec_to_box.median()
    for col, key, k in (('box', 'box', 100), ('gain5_m', 'gain5', 1)):        # location-adjusted (expected_by_location)
        e = expected_by_location(ep, col)
        out[f'{key}_exp'] = e.groupby(ep.team).mean() * k
        out[f'{key}_vs_exp'] = (ep[col].astype(float) - e).groupby(ep.team).mean() * k
    for k in OUT_ORDER: out[f'out_{_slug(k)}_pct'] = pct(ep.outcome == k)
    out['xg_per_100'] = g.xg.mean() * 100
    for k in THIRDS:
        x = ep[ep.third == k]
        out[f'shot_{k}_pct'] = (x.n_shots > 0).groupby(x.team).mean() * 100
    ts = transition_shots(D); gs = ts.groupby('team')
    out['shots_pm'] = gs.size() / nm; out['xg_pm'] = gs.xg.sum() / nm; out['goals_pm'] = gs.goal.sum() / nm
    out['xg_per_shot'] = gs.xg.mean(); out['big_chance_pct'] = gs.q_big_chance.mean() * 100
    out['fast_break_pct'] = ts.q_fast_break.fillna(False).astype(bool).groupby(ts.team).mean() * 100
    out['shots_in_box_pct'] = _in_box(ts.x, ts.y).groupby(ts.team).mean() * 100
    out['on_target_pct'] = gs.on_target.mean() * 100
    ops = fn._open_play_shots(D)
    out['xg_share_pct'] = out.xg_pm * nm / ops.groupby('team').xg.sum() * 100      # of all open-play xG
    return out.astype(float)


def _slug(k): return {'shot': 'shot', 'kept (settled attack)': 'kept', 'set piece won': 'sp_won', 'stoppage': 'stop',
                      'lost': 'lost'}[k]


METRIC_LABELS = {
    'regains_pm': 'Open-play regains per match (sequences starting with a regain)',
    'regain_height': 'Average regain height (Opta x, 0 = own goal line)',
    **{f'regain_{k}_pct': f'% of regains in the {k} third' for k in THIRDS},
    **{f'type_{k}_pct': f'% of regains by {TYPE_LABEL[k]}' for k in TYPE_ORDER},
    'first_forward_pct': '% of regains whose first pass / carry is progressive',
    'first_fwd_pass_pct': '% of regains: first action a progressive pass',
    'first_fwd_carry_pct': '% of regains: first action a progressive carry',
    'first_secure_pct': '% of regains: first pass / carry not progressive',
    'first_none_pct': '% of regains: no pass or carry before the sequence ends',
    'first_long_pct': '% of regains: first action a long ball',
    'gain5_m': 'Metres gained towards goal in the first 5 s (average)',
    'ft_pct': '% of regains outside the final third that reach it within 10 s',
    'box_pct': '% of regains reaching the box within 10 s',
    'sec_to_box': 'Seconds from regain to the box (median, when reached)',
    'box_exp': '% reaching the box expected from the regain locations (league rate per zone)',
    'box_vs_exp': 'Box reached above expected (percentage points; 0 = average team from the same regain spots)',
    'gain5_exp': 'Metres gained in 5 s expected from the regain locations',
    'gain5_vs_exp': 'Metres gained in 5 s above expected (0 = average team from the same regain spots)',
    'out_shot_pct': '% of regains with an open-play shot within 10 s',
    'out_kept_pct': '% of regains still in possession after 10 s (settled attack, part 1)',
    'out_sp_won_pct': '% of regains ending in a set piece won within 10 s',
    'out_stop_pct': '% of regains ending in another stoppage within 10 s',
    'out_lost_pct': '% of regains lost within 10 s',
    'xg_per_100': 'Open-play xG within 10 s per 100 regains',
    **{f'shot_{k}_pct': f'% of {k}-third regains with a shot within 10 s' for k in THIRDS},
    'shots_pm': 'Transition shots per match', 'xg_pm': 'Transition xG per match',
    'goals_pm': 'Transition goals per match',
    'xg_per_shot': 'xG per transition shot', 'big_chance_pct': '% of transition shots that are Opta big chances',
    'fast_break_pct': '% of transition shots flagged fast break by Opta',
    'shots_in_box_pct': '% of transition shots from inside the box', 'on_target_pct': '% of transition shots on target',
    'xg_share_pct': 'Transition share of all open-play xG (%)',
}
METRIC_DIRECTION = {
    'regains_pm': 1, 'regain_height': 1, 'regain_own_pct': 0, 'regain_middle_pct': 0, 'regain_final_pct': 1,
    **{f'type_{k}_pct': 0 for k in TYPE_ORDER}, 'first_forward_pct': 0, 'first_fwd_pass_pct': 0,
    'first_fwd_carry_pct': 0, 'first_secure_pct': 0, 'first_none_pct': 0, 'first_long_pct': 0, 'gain5_m': 0,
    'ft_pct': 1, 'box_pct': 1,
    'sec_to_box': 0, 'box_exp': 0, 'box_vs_exp': 1, 'gain5_exp': 0, 'gain5_vs_exp': 0,
    'out_shot_pct': 1, 'out_kept_pct': 0, 'out_sp_won_pct': 1, 'out_stop_pct': 0, 'out_lost_pct': -1,
    'xg_per_100': 1, **{f'shot_{k}_pct': 1 for k in THIRDS}, 'shots_pm': 1, 'xg_pm': 1, 'goals_pm': 1,
    'xg_per_shot': 1, 'big_chance_pct': 1, 'fast_break_pct': 0, 'shots_in_box_pct': 0, 'on_target_pct': 1,
    'xg_share_pct': 0,
}


def _register():
    from fmptool.gamemodel import report as gr
    for k, v in METRIC_DIRECTION.items(): gr.METRIC_DIRECTION.setdefault(k, v)


_register()


def with_rank(tab, team):
    out = bu.with_rank(tab, team, labels=METRIC_LABELS)
    for c in ('goals_pm', 'xg_pm', 'xg_per_shot'):
        if c in out.index: out.loc[c, ['team', 'league_avg']] = [round(tab.at[team, c], 3 if c == 'xg_per_shot' else 2),
                                                                 round(tab[c].mean(), 3 if c == 'xg_per_shot' else 2)]
    return out


def type_table(ep, team):
    """Per regain type and per third: share of regains, shot %, xG per 100 regains - team vs league (all regains)."""
    rows = []
    for col, keys in (('regain_type', TYPE_ORDER), ('third', THIRDS)):
        for k in keys:
            a, b = ep[(ep.team == team) & (ep[col] == k)], ep[ep[col] == k]
            rows.append({'split': 'type' if col == 'regain_type' else 'third',
                         'group': TYPE_LABEL[k] if col == 'regain_type' else f'{k} third', 'regains': len(a),
                         'share_pct': len(a) / max((ep.team == team).sum(), 1) * 100,
                         'league_share_pct': len(b) / len(ep) * 100,
                         'shot_pct': (a.n_shots > 0).mean() * 100 if len(a) else np.nan,
                         'league_shot_pct': (b.n_shots > 0).mean() * 100,
                         'xg_per_100': a.xg.mean() * 100 if len(a) else np.nan,
                         'league_xg_per_100': b.xg.mean() * 100})
    return pd.DataFrame(rows).set_index(['split', 'group']).round(1)


MIX_SUBS = {                     # main group of the first action -> sub-categories (first_mix), in bar order
    'progressive': ['short pass', 'long pass', 'carry'],
    'secure (not progressive)': ['pass', 'carry', 'long pass'],
    'no pass or carry': ['immediate loss', 'ball out / foul', 'immediate shot', 'other'],
}
MIX_MAIN = {'forward pass': 'progressive', 'forward carry': 'progressive'}     # first -> main group (else unchanged)
MIX_LABEL = {'progressive': 'Progressive', 'secure (not progressive)': 'Secure', 'no pass or carry': 'No pass or carry'}
MIX_COL = {                      # team colours (no greys: the league bars are greyscale)
    'progressive': [C['blue'], '#7fb0e8', C['aqua']],
    'secure (not progressive)': ['#6e9fd6', '#a9c6ea', '#d5e3f5'],
    'no pass or carry': [C['red'], C['orange'], '#7b5ea7', C['yellow']],
}
MIX_GREY = ['#52514e', '#898781', '#b4b3ad', '#d6d5cf']
MIX_MIN_LABEL = 10.0             # segments narrower than this (% of regains) are named after the bar, not inside


def first_sub(ep):
    """Sub-category of the first action (MIX_SUBS): progressive short pass / long pass / carry, secure pass / carry /
    long pass (long = Opta long-ball flag), and for 'no pass or carry' what happened instead: immediate loss (lost),
    ball out / foul (stoppage or set piece won), immediate shot, other (still in possession without a pass or carry,
    e.g. take-ons only)."""
    f, k, lb, o = ep['first'], ep.first_kind, ep.first_long, ep.outcome
    return pd.Series(np.select(
        [(f == 'forward pass') & lb, f == 'forward pass', f == 'forward carry',
         (f == 'secure (not progressive)') & (k == 'pass') & lb, (f == 'secure (not progressive)') & (k == 'pass'),
         f == 'secure (not progressive)', o == 'lost', o.isin(['stoppage', 'set piece won']), o == 'shot'],
        ['long pass', 'short pass', 'carry', 'long pass', 'pass', 'carry', 'immediate loss', 'ball out / foul',
         'immediate shot'], 'other'), index=ep.index)


def first_mix_table(ep, team):
    """% of regains per (main group, sub-category): team, league (all regains) and difference in points."""
    sub = first_sub(ep); main = ep['first'].replace(MIX_MAIN)
    key = pd.MultiIndex.from_tuples([(m, s_) for m, ss in MIX_SUBS.items() for s_ in ss], names=['first action', 'sub'])
    sh = lambda m: pd.crosstab(main[m], sub[m]).stack().reindex(key).fillna(0) / m.sum() * 100
    out = pd.DataFrame({'team': sh(ep.team == team), 'league': sh(ep.team.notna())})
    out['diff'] = out.team - out.league
    return out.round(1)


STATE_MIN_PTS = 3.0             # game-state splits listed in the notes: >= 3 percentage points away from the team's
STATE_MIN_Z = 1.64               # other game states, and |z| >= 1.64 (two-proportion test, ~90% two-sided)
STATE_GROUPS = {'first': ('main', ['progressive', 'secure (not progressive)', 'no pass or carry'],
                          {'secure (not progressive)': 'secure', 'no pass or carry': 'no pass or carry'}),
                'outcome': ('outcome', OUT_ORDER, {'kept (settled attack)': 'kept'})}


def state_splits(ep, team, what='first', min_pts=STATE_MIN_PTS, min_z=STATE_MIN_Z):
    """Each game state vs the team's other states: share of each first-action group (what='first') or outcome
    (what='outcome'), difference in points, z of a two-proportion test (pooled), the league share in the same state,
    and flag = |diff| >= min_pts and |z| >= min_z. Small samples (a few hundred regains per state): read the flag as
    'worth a look', not as proof."""
    col, cats, _ = STATE_GROUPS[what]
    lg = ep.assign(main=ep['first'].replace(MIX_MAIN)); x = lg[lg.team == team]
    rows = []
    for st in STATES:
        a, b = x[x.state == st], x[x.state != st]
        if not len(a) or not len(b): continue
        for k in cats:
            p1, p2, p = (a[col] == k).mean(), (b[col] == k).mean(), (x[col] == k).mean()
            se = np.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b))) if 0 < p < 1 else np.nan
            rows.append(dict(state=st, group=k, n=len(a), share=p1 * 100, other_states=p2 * 100,
                             diff=(p1 - p2) * 100, z=(p1 - p2) / se if se else np.nan,
                             league_same_state=(lg[lg.state == st][col] == k).mean() * 100))
    out = pd.DataFrame(rows)
    out['flag'] = (out['diff'].abs() >= min_pts) & (out.z.abs() >= min_z)
    return out.round(2)


def _state_text(ep, team, what):
    """'winning: progressive 7% (other states 11%, n=315)' for the flagged splits, '; '-joined."""
    sp = state_splits(ep, team, what); short = STATE_GROUPS[what][2]
    f = sp[sp.flag]
    if f.empty: return 'no clear differences between game states'
    return '; '.join(f'{r.state}: {short.get(r.group, r.group)} {r.share:.0f}% (other states {r.other_states:.0f}%, '
                     f'n={int(r.n)})' for r in f.itertuples())


def first_action_table(ep, team):
    """Per first action: share of regains and the outcome mix at 10 s - team, plus the league share."""
    x = ep[ep.team == team]
    m = outcome_mix(x, 'first').reindex(FIRST_ORDER)
    m['share_pct'] = (m.n / len(x) * 100).round(1)
    m['league_share_pct'] = (ep['first'].value_counts(normalize=True) * 100).reindex(FIRST_ORDER).round(1)
    m.index.name = 'first action'
    return m[['n', 'share_pct', 'league_share_pct'] + OUT_ORDER + ['box', 'xg_per_100']]


# ------------------------------------------------------------------ players
def regainers(D, ep, team, min_minutes=270, include_keeper=False):
    """Per player: regains (team's first touch of a regain sequence), share beyond the own third, regains followed by
    a shot within 10 s - totals and per 90."""
    x = ep[ep.team == team]; g = x.groupby('regain_player')
    out = pd.DataFrame({'minutes': fn._minutes(D, team)})
    out['regains'] = g.size(); out['beyond_own_pct'] = (x.third != 'own').groupby(x.regain_player).mean() * 100
    out['to_shot'] = (x.n_shots > 0).groupby(x.regain_player).sum(); out['xg'] = g.xg.sum()
    out = out.fillna(0)
    for k in ('regains', 'to_shot', 'xg'): out[f'{k}_p90'] = out[k] / out.minutes.clip(lower=1) * 90
    out['role'] = pg._main_role(D, team); out.index.name = 'player'
    out = out[(out.minutes >= min_minutes) & (out.regains > 0)].sort_values('regains_p90', ascending=False)
    if not include_keeper: out = out[out.role != 'goalkeeper']
    out['minutes'] = out.minutes.round()
    return out[['role', 'minutes', 'regains', 'beyond_own_pct', 'to_shot', 'xg', 'regains_p90', 'to_shot_p90',
                'xg_p90']].round(2)


def transition_passes(D, team):
    """Own completed open-play passes in the transition window; receiver = next own on-ball player."""
    t = D['touches']; o = t[t.own & (t.team == team)]
    nxt = o.groupby('seq_id')[['playerName', 'role']].shift(-1)
    p = o[(o.typeId == 1) & (o.outcome == 1)].assign(receiver=nxt.playerName, receiver_role=nxt.role)
    return p[(p.phase == 'att_transition') & p.receiver.notna() & (p.playerName != p.receiver)]


network_passes = _rebind(fn.network_passes, finishing_passes=transition_passes)
network_data = _rebind(fn.network_data, network_passes=network_passes)
pass_involvement = _rebind(fn.pass_involvement, finishing_passes=transition_passes)


# ------------------------------------------------------------------ figures
PROFILE_X = ('Directness', [('first_forward_pct', +1), ('first_long_pct', +1), ('gain5_m', +1), ('out_kept_pct', -1)])
PROFILE_Y = ('Threat', [('box_pct', +1), ('out_shot_pct', +1), ('xg_per_100', +1), ('xg_per_shot', +1)])
PROFILE_QUADRANTS = {'tr': 'Direct and dangerous', 'tl': 'Controlled and dangerous', 'br': 'Direct, little threat',
                     'bl': 'Controlled, little threat'}
PROFILE_SHORT = {'first_forward_pct': '% first action progressive', 'first_long_pct': '% first action a long ball',
                 'gain5_m': 'metres gained in 5 s', 'out_kept_pct': '% still in possession after 10 s',
                 'box_pct': '% reaching the box', 'out_shot_pct': '% with a shot', 'xg_per_100': 'xG per 100 regains',
                 'xg_per_shot': 'xG per shot'}
HEIGHT_CORNERS = {'tr': 'Many, high', 'tl': 'Few, high', 'br': 'Many, deep', 'bl': 'Few, deep'}
SPEED_CORNERS = {'tr': 'Fast and deep', 'tl': 'Slower, still deep', 'br': 'Fast, stops short',
                 'bl': 'Slow and short'}
VOLUME_QUALITY_CORNERS = fn.VOLUME_QUALITY_CORNERS


def profile_table(ep, D):
    from fmptool.common import display as gd
    tab = team_table(ep, D); out = {}
    for nm, spec in (PROFILE_X, PROFILE_Y):
        s, p, _ = gd.composite_scores(tab, spec); out[f'{nm.lower()}_score'] = s; out[f'{nm.lower()}_pct'] = p
    return pd.DataFrame(out).round(2).sort_values('threat_pct', ascending=False)


def fig_transition_profile(ep, D, team, logos=None):
    from fmptool.common import display as gd
    return gd.fig_profile_map(team_table(ep, D), team, PROFILE_X, PROFILE_Y,
                              title=gc.titled('Direct vs controlled, and how dangerous'),
                              subtitle='League percentile of each composite index (50 = league midpoint) · hover a '
                                       'team for the metrics behind it',
                              quadrants=PROFILE_QUADRANTS, logos=logos, labels=PROFILE_SHORT)


FUNNEL = [                       # (key, label) - the chain from regain to goal, per match
    ('regains', 'Regains'), ('final_third', 'Final third reached'), ('box', 'Box reached'), ('shots', 'Shots'),
    ('on_target', 'Shots on target'), ('xg', 'xG'), ('goals', 'Goals'),
]


FUNNEL_TOL = 5.0                # bars within +-5 of the league average are grey ('about average')


def funnel_table(ep, D):
    """Per team and match: regains, transitions reaching the final third (regains in it count as reached) and the box
    within 10 s, transition shots, shots on target, xG, goals."""
    tt = team_table(ep, D); nm = ep.groupby('team').match_id.nunique().reindex(tt.index)
    ft = (ep.ft | (ep.third == 'final')).groupby(ep.team).sum()
    out = pd.DataFrame({'regains': tt.regains_pm, 'final_third': ft / nm, 'box': ep.box.groupby(ep.team).sum() / nm,
                        'shots': tt.shots_pm, 'on_target': tt.shots_pm * tt.on_target_pct / 100, 'xg': tt.xg_pm,
                        'goals': tt.goals_pm})
    return out.astype(float)


def fig_funnel(ep, D, team):
    """Bars: the team's transition chain per match as an index of the league average (league = 100, dashed line);
    green above, red below, grey within FUNNEL_TOL. Hover: per-match values, league average, rank. Steps after the
    shot rest on few shots."""
    import plotly.graph_objects as go
    f = funnel_table(ep, D); me, avg = f.loc[team], f.mean(); idx = me / avg * 100
    rk = f.rank(ascending=False, method='min').loc[team].astype(int)
    x = ep[ep.team == team]; ts = transition_shots(D); n_sh = int((ts.team == team).sum())
    n_gl = int(ts[ts.team == team].goal.sum())
    lab = [lb for _, lb in FUNNEL]; keys = [k for k, _ in FUNNEL]
    col = [C['grey'] if abs(v - 100) < FUNNEL_TOL else C['aqua'] if v > 100 else C['red'] for v in idx[keys]]
    fig = go.Figure(go.Bar(
        x=lab, y=idx[keys], marker=dict(color=col, line=dict(color=C['surface'], width=1)),
        text=[f'{v:.0f}' for v in idx[keys]], textposition='outside', cliponaxis=False,
        customdata=np.c_[me[keys], avg[keys], rk[keys]],
        hovertemplate='%{x}<br>' + gc.display_name(team) + ': %{customdata[0]:.2f} per match (rank '
                      '%{customdata[2]:.0f} of ' + str(len(f)) + ')<br>league average: %{customdata[1]:.2f}<br>index '
                      '%{y:.0f}<extra></extra>'))
    fig.add_hline(y=100, line=dict(color=C['ink2'], dash='dash', width=1.5),
                  annotation=dict(text='league average = 100', font=dict(size=11, color=C['ink2'])),
                  annotation_position='top right')
    top = max(150, float(idx[keys].max()) + 15)
    return _layout(fig, gc.titled(f'{gc.display_name(team)}: from regain to goal, per match vs the league average '
                                  '(league = 100)')
                   + f'<br><sup>{len(x)} regains in {x.match_id.nunique()} matches · reached = within 10 s of the '
                     f'regain · shots on target, xG and goals rest on {n_sh} shots and {n_gl} goals: small samples · '
                     f'grey = within {FUNNEL_TOL:.0f} of the average · hover a bar for the values and the rank</sup>',
                   height=420, showlegend=False, yaxis=dict(range=[0, top], gridcolor=C['grid'], title='index'),
                   xaxis=dict(title=None))


def _scatter(ep, D, team, x, y, xlab, ylab, title, sub, corners, logos=None, xfmt='.1f', yfmt='.1f'):
    fig = pg._league_scatter(team_table(ep, D), team, x, y, xlab, ylab,
                             gc.titled(title) + f'<br><sup>{sub}dashed lines = league averages</sup>', xfmt=xfmt,
                             yfmt=yfmt, logos=logos)
    return fn._corner_pills(fig, corners)


def fig_height_vs_volume(ep, D, team, logos=None):
    """League scatter: regains per match vs average regain height, corners HEIGHT_CORNERS."""
    return _scatter(ep, D, team, 'regains_pm', 'regain_height', 'Open-play regains per match',
                    'Average regain height (Opta x)',
                    'How often and how high the ball is won back (one point per team)',
                    'regain = the first own touch of a possession won in open play · ', HEIGHT_CORNERS, logos)


def fig_regain_map(ep, team):
    """Zone map of the team's regains (share per zone: thirds split in two x 5 lanes); lane labels = lane share."""
    from fmptool.common import plotting as gp
    x = ep[ep.team == team]
    lane_sh = pd.Series(np.asarray(gc.lane(x.y_reg))).value_counts(normalize=True) * 100
    th, lg = (x.third.value_counts(normalize=True) * 100).reindex(THIRDS), (
        ep.third.value_counts(normalize=True) * 100).reindex(THIRDS)
    fig = gp.plotly_pitch(
        title=gc.titled(f'{gc.display_name(team)}: where the ball is won back (share of {len(x)} open-play regains)')
        + '<br><sup>own / middle / final third ' + ' / '.join(f'{v:.0f}%' for v in th) + ' (league '
        + ' / '.join(f'{v:.0f}%' for v in lg) + ') · right labels = share per lane</sup>',
        lanes=True, lane_labels={ln: f'<b>{lane_sh.get(ln, 0):.0f}%</b>' for ln in gc.LANES}, height=560)
    return gp.add_zone_heatmap(fig, x.x_reg, x.y_reg, np.array([0, 100 / 6, gc.THIRD1, 50, gc.THIRD2, 500 / 6, 100]),
                               np.array(gc.LANE_EDGES[:-1] + [100.0]))


def fig_regain_types(ep, team):
    """Grouped bars: share of regains by type, team vs league; hover = shot % within 10 s after that type."""
    import plotly.graph_objects as go
    tb = type_table(ep, team).xs('type').iloc[::-1]; name = gc.display_name(team)
    fig = go.Figure()
    fig.add_bar(y=tb.index, x=tb.league_share_pct, name='league', orientation='h', marker_color=C['grey'],
                customdata=tb.league_shot_pct, hovertemplate='%{y}<br>league: %{x:.1f}% of regains<br>'
                                                             'shot within 10 s after %{customdata:.1f}%<extra></extra>')
    fig.add_bar(y=tb.index, x=tb.share_pct, name=name, orientation='h', marker_color=C['blue'],
                customdata=np.c_[tb.shot_pct.fillna(0), tb.regains],
                hovertemplate='%{y}<br>' + name + ': %{x:.1f}% of regains (n=%{customdata[1]:.0f})<br>shot within 10 s '
                              'after %{customdata[0]:.1f}%<extra></extra>')
    return _layout(fig, gc.titled(f'{name}: how the ball is won back (% of open-play regains)')
                   + '<br><sup>type = Opta event of the first own touch · hover for the shot rate after each '
                     'type</sup>',
                   height=340, barmode='group', xaxis=dict(ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=-0.2, traceorder='reversed'))


def _stacked(m, labels, title, height, legend_y=-0.2, order=OUT_ORDER, colors=OUT_COL, width=2):
    import plotly.graph_objects as go
    fig = go.Figure()
    for k in order:
        fig.add_bar(y=labels, x=m[k], name=k, orientation='h',
                    marker=dict(color=colors[k], line=dict(color=C['surface'], width=width)),
                    hovertemplate='%{y}<br>' + k + ': %{x:.1f}%<extra></extra>')
    return _layout(fig, title, height=height, barmode='stack',
                   xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   legend=dict(orientation='h', y=legend_y, traceorder='normal'))


def fig_first_action_mix(ep, team):
    """Counter or control, first plot: one pair of horizontal stacked bars per first action (team in colour, league in
    greys), bar length = share of regains, segments = sub-categories (MIX_SUBS). Segments of at least MIX_MIN_LABEL
    are labelled inside; the narrower ones are named after the bar total. Hover: every value."""
    import plotly.graph_objects as go
    tb = first_mix_table(ep, team); name = gc.display_name(team)
    who = [(name, 'team'), ('League', 'league')]
    y = [[MIX_LABEL[m] for m in MIX_SUBS for _ in who], [w for _ in MIX_SUBS for w, _ in who]]
    fig = go.Figure()
    for i in range(max(len(v) for v in MIX_SUBS.values())):
        for wi, (wname, col) in enumerate(who):
            xs, ys0, ys1, txt, hov, cols = [], [], [], [], [], []
            for m, subs in MIX_SUBS.items():
                if i >= len(subs): continue
                v = tb.at[(m, subs[i]), col]
                xs.append(v); ys0.append(MIX_LABEL[m]); ys1.append(wname)
                txt.append(f'{subs[i]} {v:.1f}' if v >= MIX_MIN_LABEL else '')
                cols.append(MIX_COL[m][i] if col == 'team' else MIX_GREY[i])
                hov.append(f'{MIX_LABEL[m]} · {subs[i]}<br>{wname}: {v:.1f}% of regains'
                           + (f'<br>vs league {tb.at[(m, subs[i]), "diff"]:+.1f} points' if col == 'team' else ''))
            fig.add_bar(y=[ys0, ys1], x=xs, orientation='h', text=txt, textposition='inside', insidetextanchor='middle',
                        textfont=dict(color=[C['ink'] if c in ('#d5e3f5', '#a9c6ea', '#d6d5cf', '#b4b3ad', '#7fb0e8',
                                                                C['yellow']) else 'white' for c in cols]),
                        marker=dict(color=cols, line=dict(color=C['surface'], width=1)), hovertext=hov,
                        hovertemplate='%{hovertext}<extra></extra>', showlegend=False)
    tot = [tb.loc[m, c].sum() for m in MIX_SUBS for _, c in who]
    small = [', '.join(f'{s_} {tb.at[(m, s_), c]:.1f}' for s_ in subs if 0 < tb.at[(m, s_), c] < MIX_MIN_LABEL)
             for m, subs in MIX_SUBS.items() for _, c in who]
    fig.add_scatter(y=y, x=[t + 0.8 for t in tot], mode='text', textposition='middle right', showlegend=False,
                    text=[f'<b>{t:.1f}%</b>' + (f'  ·  {sm}' if sm else '') for t, sm in zip(tot, small)],
                    textfont=dict(size=12, color=C['ink']), hoverinfo='skip')
    return _layout(fig, gc.titled(f'{name}: first action after a regain (% of open-play regains) vs the league')
                   + '<br><sup>bar = main category (the three add up to 100%) · segments = sub-categories, narrow ones '
                     'named after the bar · progressive = ≥ 25% and ≥ 5 m closer to goal · long pass = Opta long-ball '
                     'flag · '
                     'no pass or carry = what happened instead · hover for every value</sup>',
                   height=520, barmode='stack', margin=dict(l=10, r=20),
                   xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']),
                   yaxis=dict(autorange='reversed', tickfont=dict(size=12)))


def fig_first_by_state(ep, team):
    """First action after a regain by game state: per state a pair of 100% stacked bars (team in colour, league in
    greys) with the three main groups (progressive / secure / no pass or carry). Labels inside, n in the axis label;
    hover adds the team's other states and z (state_splits)."""
    import plotly.graph_objects as go
    sp = state_splits(ep, team, 'first'); name = gc.display_name(team)
    groups = list(MIX_SUBS); lab = {'progressive': 'progressive', 'secure (not progressive)': 'secure',
                                    'no pass or carry': 'no pass or carry'}
    tcol = {'progressive': C['blue'], 'secure (not progressive)': '#a9c6ea', 'no pass or carry': C['red']}
    gcol = {'progressive': '#52514e', 'secure (not progressive)': '#d6d5cf', 'no pass or carry': '#898781'}
    states = [st for st in STATES[::-1] if st in set(sp.state)]                      # winning on top
    n = sp.groupby('state').n.first()
    y = [[f'{st} (n={int(n[st])})' for st in states for _ in (0, 1)], [w for _ in states for w in (name, 'League')]]
    fig = go.Figure()
    for g in groups:
        r = sp[sp.group == g].set_index('state')
        xs, txt, col, hov = [], [], [], []
        for st in states:
            for who in (name, 'League'):
                v = r.at[st, 'share'] if who == name else r.at[st, 'league_same_state']
                xs.append(v); txt.append(f'{lab[g]} {v:.0f}%' if v >= 10 else f'{v:.0f}%')
                col.append(tcol[g] if who == name else gcol[g])
                hov.append(f'{st} · {who}<br>{lab[g]}: {v:.1f}% of regains'
                           + (f'<br>{name} in the other states: {r.at[st, "other_states"]:.1f}% '
                              f'(z {r.at[st, "z"]:+.1f})' if who == name else ''))
        fig.add_bar(y=y, x=xs, orientation='h', name=lab[g], text=txt, textposition='inside',
                    insidetextanchor='middle', marker=dict(color=col, line=dict(color=C['surface'], width=1)),
                    textfont=dict(color=[C['ink'] if c in ('#a9c6ea', '#d6d5cf') else 'white' for c in col]),
                    hovertext=hov, hovertemplate='%{hovertext}<extra></extra>', showlegend=False)
    return _layout(fig, gc.titled(f'{name}: first action after a regain by game state (% of regains) vs the league')
                   + '<br><sup>blue = progressive pass or carry · light = secure · red = no pass or carry (lost, out, '
                     'shot) · league in greys, same order · hover for the other game states and z</sup>',
                   height=460, barmode='stack', margin=dict(l=10, r=20),
                   xaxis=dict(range=[0, 100], ticksuffix='%', gridcolor=C['grid']), yaxis=dict(autorange='reversed'))


def fig_first_action(ep, team):
    """Counter or control: one stacked bar per first action (outcome at 10 s), labelled with its share of regains."""
    tb = first_action_table(ep, team).dropna(subset=['n']).iloc[::-1]
    lab = [f'{k} · {r.share_pct:.0f}% of regains (league {r.league_share_pct:.0f}%, n={int(r.n)})'
           for k, r in tb.iterrows()]
    return _stacked(tb, lab, gc.titled(f'{gc.display_name(team)}: first action after the regain and how the '
                                       'transition ends (% of regains, outcome at 10 s)')
                    + '<br><sup>first action = first own pass or carry · forward = progressive (≥ 25% and ≥ 5 m '
                      'closer to goal) · kept = still in possession after 10 s: the attack continues in part 1</sup>',
                    height=420)


def fig_outcomes_by_state(ep, team):
    m = outcome_mix(ep[ep.team == team], 'state').reindex(STATES).dropna(subset=['n'])
    lab = [f'{i} (n={int(r.n)}, box {r.box:.0f}%)' for i, r in m.iterrows()]
    return _stacked(m, lab, gc.titled(f'{gc.display_name(team)}: how transitions end, by game state (% of regains, '
                                      'outcome at 10 s)'), height=360)


def fig_outcomes_league(ep, team):
    m = outcome_mix(ep, 'team').sort_values('kept (settled attack)')
    lab = [f'<b>{gc.display_name(i)}</b>' if i == team else gc.display_name(i) for i in m.index]
    return _stacked(m, lab, gc.titled('How transitions end, every team (% of regains, outcome at 10 s; sorted by the '
                                      'share still in possession)'), height=660, legend_y=-0.08, width=1)


def fig_speed_vs_depth(ep, D, team, logos=None):
    """League scatter: metres gained in the first 5 s (raw) vs box reached within 10 s above expected for the regain
    locations (expected_by_location), corners SPEED_CORNERS. Only the box axis is adjusted: across teams box reached
    tracks regain height (r ~ 0.8) while metres gained does not (r ~ 0.1)."""
    tt = team_table(ep, D)
    fig = _scatter(ep, D, team, 'gain5_m', 'box_vs_exp', 'Metres gained towards goal in the first 5 s (average, not '
                   'adjusted)', 'Box reached within 10 s above expected (points)',
                   'Speed vs depth of transitions, depth adjusted for where the ball is won (one point per team)',
                   'gain = furthest point reached in 5 s minus the regain point · box above expected = actual minus '
                   'the league rate from the same regain zones (0 = average team from the same spots) · ',
                   SPEED_CORNERS, logos, yfmt='+.2f')
    for tr_ in fig.data:                          # hover: add the raw box % and the expected %
        if tr_.hovertemplate and tr_.text is not None and len(tr_.text):
            names = {gc.display_name(i): i for i in tt.index}
            tr_.customdata = [[tt.at[names[n], 'box_pct'], tt.at[names[n], 'box_exp']] for n in tr_.text]
            tr_.hovertemplate = tr_.hovertemplate.replace(
                '<extra>', '<br>box reached %{customdata[0]:.1f}% (expected %{customdata[1]:.1f}%)<extra>')
    return fig


def fig_speed_vs_depth_adj(ep, D, team, logos=None):
    """League scatter, location-adjusted: metres gained in the first 5 s above expected vs box reached above expected
    (expected = league average from the same regain zones; 0 lines = average team from the same spots)."""
    fig = _scatter(ep, D, team, 'gain5_vs_exp', 'box_vs_exp', 'Metres gained in the first 5 s above expected',
                   'Box reached within 10 s above expected (points)',
                   'Speed vs depth of transitions, adjusted for where the ball is won (one point per team)',
                   'expected = league average from the same regain zones (10 depth bands x 5 lanes) · 0 = what an '
                   'average team does from the same spots · hover for the raw values · ', SPEED_CORNERS, logos,
                   xfmt='+.2f', yfmt='+.2f')
    return fig


def fig_by_third(ep, team):
    """Grouped bars by regain third (middle and final; own-third regains almost never reach the box): % reaching the
    box and % with a shot within 10 s, team vs league."""
    import plotly.graph_objects as go
    tb = type_table(ep, team).xs('third'); name = gc.display_name(team)
    bx = lambda d: d.groupby('third', observed=True).box.mean().reindex(THIRDS) * 100
    tb['box'], tb['league_box'] = bx(ep[ep.team == team]).values, bx(ep).values
    tb = tb.drop(index='own third')               # own-third regains almost never reach the box (< 1%)
    lab = [f'{g} (n={int(n)})' for g, n in zip(tb.index, tb.regains)]
    fig = go.Figure()
    for col, nm, c in (('league_box', 'box reached - league', '#c3c2b7'), ('box', f'box reached - {name}', '#9fbfe8'),
                       ('league_shot_pct', 'shot - league', C['grey']), ('shot_pct', f'shot - {name}', C['blue'])):
        fig.add_bar(x=lab, y=tb[col], name=nm, marker_color=c, hovertemplate='%{x}<br>' + nm + ': %{y:.1f}%'
                                                                               '<extra></extra>')
    return _layout(fig, gc.titled(f'{name}: box reached and shots within 10 s, by where the ball was won (% of '
                                  'regains)') + '<br><sup>middle and final third only: own-third regains reach the box '
                                                'in under 1% of cases</sup>', height=400, barmode='group',
                   yaxis=dict(ticksuffix='%', gridcolor=C['grid']), legend=dict(orientation='h', y=-0.18))


def fig_volume_vs_quality(ep, D, team, logos=None):
    return _scatter(ep, D, team, 'shots_pm', 'xg_per_shot', 'Transition shots per match', 'xG per transition shot',
                    'Transition shot volume vs quality (one point per team)', 'open-play shots within 10 s of a regain '
                    '· ', VOLUME_QUALITY_CORNERS, logos, yfmt='.3f')


_fig_shot_map = _rebind(fn.fig_shot_map, finishing_shots=transition_shots, goal_sequences=goal_sequences)
_fig_creation = _rebind(fn.fig_creation, creation_table=creation_table)
_fig_shooters = _rebind(fn.fig_shooters, shooters=shooters)


def _retitle(fig, old, new):
    t = fig.layout.title.text
    assert old in t, f'title changed in finishing: {old!r}'
    return fig.update_layout(title=dict(text=t.replace(old, new)))


def fig_shot_map(D, team):
    """fn.fig_shot_map on the transition shots: colour = action before the shot, size = xG, star = goal (click to
    replay the sequence; 'Goals only' checkbox). In Jupyter show it with gp.show(fig)."""
    return _retitle(_fig_shot_map(D, team), 'open-play shots from settled attacks', 'transition shots (within 10 s '
                                                                                    'of a regain)')


def fig_creation(D, team):
    return _retitle(_fig_creation(D, team), 'how open-play chances are created', 'how transition chances are created')


def fig_shooters(D, team, min_minutes=270, top=10):
    return _retitle(_fig_shooters(D, team, min_minutes, top), 'shooters in settled attacks', 'transition shooters')


# ------------------------------------------------------------------ transition passing network (whole pitch)
def transition_network_widget(D, team, xi_overrides=None, min_pair=3, min_involvements=6, height=540):
    """Passing network of the transition window (completed open-play passes in the first 10 s after a regain), whole
    pitch, same widget as the other networks (bu._PN_JS / _PN_CSS; striker-slot fix via fn.network_passes)."""
    import json, uuid
    from fmptool.common import plotting as gp
    data = network_data(D, team, xi_overrides)
    xr = [-3, 103.5]
    fig = gp.plotly_pitch(height=height)
    fig.update_layout(title=None, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(range=xr))
    title = gc.titled(f'{gc.display_name(team)}: passing network in the first {WINDOW_S:.0f} s after a regain')
    sub = (f'dot = average position of passes and receptions · size = involvements · arrow = passer → receiver '
           f'(≥{min_pair} passes that way; double arrow = both ways) · width = passes on the link · '
           f'{data["n_matches"]} matches · tick players to rebuild the network from the passes between them')
    data.update(fig=json.loads(fig.to_json()), minPair=min_pair, minInv=min_involvements, minShare=15, abbr=ROLE_ABBR,
                edgeRgb=','.join(map(str, bu.EDGE_RGB)), grey=C['grey'], ink=C['ink'], blue=C['blue'],
                xiTitle='Most common XI' + (' (analyst picks)' if xi_overrides else ''))
    uid = 'pn-' + uuid.uuid4().hex[:8]
    width = int((height - 20) * (xr[1] - xr[0]) * 1.05 / (106 * .68)) + 30
    frag = (bu._PN_CSS
            + f'<div class="pn-wrap" id="{uid}"><div class="pn-plot" style="height:{height}px;width:{width}px"></div>'
            f'<div class="pn-side"><div class="pn-list" style="max-height:{height - 30}px"></div>'
            '<div class="pn-status"></div></div></div>'
            + '<script>' + bu._PN_JS.replace('__ID__', uid).replace('__DATA__', json.dumps(data, ensure_ascii=False))
            .replace('</', '<\\/') + '</script>')
    return bu.PassNetworkWidget(frag, title, sub, height)


def _regainer_podium(tab, team_name, title, top=3, n_list=5):
    return fn._stat_podium(tab, team_name, title, [('regains_p90', 'regains', 'regains', '.1f', '.0f'),
                                                   ('to_shot_p90', 'to_shot', 'followed by a shot', '.2f', '.0f')],
                           lambda r: f'{r.beyond_own_pct:.0f}% beyond own third', top, n_list)


# ------------------------------------------------------------------ report chapter
QUESTIONS_TRANSITION = {        # note key -> (section id = 2.x subsection id in gr.REPORT_STRUCTURE, title)
    'Q1': ('at-regains', 'Winning the Ball'),
    'Q2': ('at-counter', 'Counter or Control'),
    'Q3': ('at-speed', 'Speed and Depth'),
    'Q4': ('at-chances', 'Chance Quality'),
    'Q5': ('at-network', 'Passing Network'),
}
CHAPTER_ID = 'attacking-transition'      # = the part id: the chapter fills part 2 (gr.write_report)

TRANSITION_METHOD = """
**Glossary**
- **Regain**: a possession sequence that starts when the team wins the ball in open play (the other side had control
  and lost it without a stoppage). Keeper claims and catches start a 'keeper' sequence and are not regains; set
  pieces are not transitions. Regain point = the team's first own touch.
- **Transition window**: the first 10 s of that sequence - the same 10 s that part 1 (build-up, progression,
  finishing) leaves out. After 10 s the attack belongs to part 1, so no action or shot is counted twice.
- **Regain type** (Opta event of the first own touch): tackle; interception (incl. blocked pass); keeper (the
  goalkeeper's touch, e.g. collecting a through ball that ran through); loose ball / misplaced pass (ball recovery,
  ball touch, clearance, or a first-time pass after an opponent's misplaced pass - Opta logs no interception then).
- **First action**: the first own pass or carry in the window. Forward = progressive (at least 25% and 5 m closer to
  goal); 'secure' = any other pass or carry; 'no pass or carry' = the sequence ended first (lost, cleared, shot).
- **Outcome at 10 s**: shot (open-play shot within 10 s), kept (still in possession after 10 s: the attack goes on
  as a settled attack), set piece won, stoppage (other), lost.
- **Final third / box reached**: an own touch there, or a completed pass or carry ending there, within 10 s. Final
  third reached is measured on regains outside the final third only. **Metres gained in 5 s**: furthest point
  reached towards goal in the first 5 s, minus the regain point.
- **Box reached above expected**: actual box-reached rate minus the rate an average team gets from the same regain
  spots (league rate per zone: 10 depth bands x 5 lanes, summed over the team's regains). Only depth is adjusted:
  across teams, box reached follows regain height closely, metres gained in 5 s hardly at all.
- **Shot creation**, **xG proxy**, **xGOT** and the **goal replay**: as in 1.3 Finishing, on transition shots.
- **Passing network**: completed open-play passes inside the transition window, whole pitch, same rules as the
  other networks.

**Limits**
- No tracking data: we do not know how many opponents were behind the ball at the regain, so 'counter-attack' here
  means 'within 10 s of winning the ball', not 'against an unbalanced defence'. There are no pressure events either.
- The regain counts include loose balls and the keeper collecting long balls: they describe where possession starts,
  not how good the press is (that belongs to part 3, Defensive Organisation).
- Opta's fast-break flag is an input of the xG proxy, so transition xG partly carries Opta's own judgement. Transition
  samples are small (a few dozen shots per team): treat xG per shot differences of a few hundredths, and goals, as
  noise.
- The 10 s cut is a convention: a slow, controlled start that turns into a chance at 12 s counts as finishing.
- 'Above expected' adjusts for where the ball is won, not for how the opponent was set up at that moment.
"""


def transition_findings(ep, D, team):
    """Auto-generated, number-backed statements per section (keys 'league', 'Q1'..'Q5')."""
    from fmptool.gamemodel import report as gr
    R, P = gr._rank, gr._pct
    x = ep[ep.team == team]; tt = team_table(ep, D); T = tt.loc[team]; name = gc.display_name(team); F = {}
    pt = profile_table(ep, D); px, py = pt.loc[team, 'directness_pct'], pt.loc[team, 'threat_pct']
    quad = PROFILE_QUADRANTS[('t' if py >= 50 else 'b') + ('r' if px >= 50 else 'l')]
    F['league'] = [
        f'{name} have {len(x)} open-play regains in {x.match_id.nunique()} matches ({T.regains_pm:.1f} per match, '
        f'{R(tt.regains_pm, team)}).',
        f'Within 10 s: {P(T.box_pct, 1)} reach the box ({R(tt.box_pct, team)}), {P(T.out_shot_pct, 1)} end in a shot '
        f'({R(tt.out_shot_pct, team)}); {P(T.out_kept_pct)} are still in possession after 10 s '
        f'({R(tt.out_kept_pct, team)}).',
        f'Transition xG {T.xg_pm:.2f} per match ({R(tt.xg_pm, team)}; league {tt.xg_pm.mean():.2f}) = '
        f'{P(T.xg_share_pct)} of all open-play xG ({R(tt.xg_share_pct, team)}; league {P(tt.xg_share_pct.mean())}).',
        f'Profile map: Directness at the {gr._ord(int(round(px)))} league percentile, Threat at the '
        f'{gr._ord(int(round(py)))} - "{quad.lower()}" '
        'side of the map.',
    ]
    fu = funnel_table(ep, D); fi = fu.loc[team] / fu.mean() * 100
    F['league'].append('From regain to goal, per match vs the league average (= 100): ' + ', '.join(
        f'{lb if k == "xg" else lb.lower()} {fi[k]:.0f}' for k, lb in FUNNEL) + '.')
    tb = type_table(ep, team)
    F['Q1'] = [
        f'Average regain height {T.regain_height:.1f} ({R(tt.regain_height, team)}; league '
        f'{tt.regain_height.mean():.1f}); own / middle / final third {P(T.regain_own_pct)} / {P(T.regain_middle_pct)}'
        f' / {P(T.regain_final_pct)} (league {P(tt.regain_own_pct.mean())} / {P(tt.regain_middle_pct.mean())} / '
        f'{P(tt.regain_final_pct.mean())}).',
        'By type: ' + ', '.join(f'{g} {r.share_pct:.0f}% (league {r.league_share_pct:.0f}%)'
                                for g, r in tb.xs('type').iterrows()) + '.',
        'Shot within 10 s by regain third: ' + ', '.join(
            f'{g} {r.shot_pct:.1f}% (league {r.league_shot_pct:.1f}%, n={int(r.regains)})'
            for g, r in tb.xs('third').iterrows()) + '.',
    ]
    fa = first_action_table(ep, team)
    st = outcome_mix(x, 'state').reindex(STATES)
    F['Q2'] = [
        f'First action progressive after {P(T.first_forward_pct)} of regains ({R(tt.first_forward_pct, team)}; '
        f'league {P(tt.first_forward_pct.mean())}): pass {P(T.first_fwd_pass_pct, 1)}, carry '
        f'{P(T.first_fwd_carry_pct, 1)} ({R(tt.first_fwd_carry_pct, team)}).',
        'Outcome at 10 s: ' + ', '.join(f'{k} {v:.0f}%' for k, v in outcome_mix(x).items())
        + f' (lost: {R(tt.out_lost_pct, team)}).',
        'Shot rate by first action: ' + ', '.join(f'{k} {r.shot:.0f}% (n={int(r.n)})' for k, r in fa.iterrows()
                                                    if r.n > 0) + '.',
        'By game state (shot / kept / lost): ' + '; '.join(
            f'{s} {r.shot:.0f} / {r["kept (settled attack)"]:.0f} / {r.lost:.0f}% (n={int(r.n)})'
            for s, r in st.dropna(subset=['n']).iterrows()) + '.',
    ]
    F['Q3'] = [
        f'{T.gain5_m:.1f} m gained towards goal in the first 5 s ({R(tt.gain5_m, team)}; league '
        f'{tt.gain5_m.mean():.1f}).',
        f'{P(T.ft_pct)} of regains outside the final third reach it within 10 s ({R(tt.ft_pct, team)}); '
        f'{P(T.box_pct, 1)} of all regains reach the box ({R(tt.box_pct, team)}; league {P(tt.box_pct.mean(), 1)}); '
        f'expected from the regain spots {P(T.box_exp, 1)}, so {T.box_vs_exp:+.1f} points above expected '
        f'({R(tt.box_vs_exp, team)}).',
        f'When the box is reached it takes {T.sec_to_box:.1f} s (median; league {tt.sec_to_box.mean():.1f} s).',
    ]
    ct = creation_table(D, team); sh = shooters(D, team).head(3)
    F['Q4'] = [
        f'{T.shots_pm:.2f} transition shots per match ({R(tt.shots_pm, team)}), {T.xg_per_shot:.3f} xG per shot '
        f'({R(tt.xg_per_shot, team)}; league {tt.xg_per_shot.mean():.3f}), {P(T.on_target_pct)} on target '
        f'({R(tt.on_target_pct, team)}).',
        f'{P(T.shots_in_box_pct)} of transition shots from inside the box ({R(tt.shots_in_box_pct, team)}); '
        f'{P(T.big_chance_pct)} big chances ({R(tt.big_chance_pct, team)}).',
        'By the action before the shot (shots, xG per shot vs league): ' + ', '.join(
            f'{k} {int(r.shots)}, {r.xg_per_shot:.3f} vs {r.league_xg_per_shot:.3f}'
            for k, r in ct.iterrows() if r.shots >= 5) + '.',
        'Transition shooters (xG per 90, ≥ 270 min): ' + ', '.join(
            f'{p} {r.xg_p90:.2f} ({int(r.shots)} shots, {int(r.goals)} goals)' for p, r in sh.iterrows()) + '.',
    ]
    nw, _, _ = network_passes(D, team); inv = pass_involvement(D, team).head(3); rg = regainers(D, ep, team).head(3)
    links = nw.groupby(['playerName', 'receiver']).size().nlargest(3)
    F['Q5'] = [
        f'{len(nw)} completed passes inside the transition window between the 11 most played positions '
        f'({len(nw) / max(nw.match_id.nunique(), 1):.0f} per match).',
        'Most frequent links: ' + ', '.join(f'{bu._surname(a)} → {bu._surname(b)} {n}' for (a, b), n in links.items())
        + '.',
        'Most involved per 90 (≥ 270 min): ' + ', '.join(f'{p} {r.total_p90:.1f}' for p, r in inv.iterrows()) + '.',
    ]
    F['Q1'].insert(1, f'Open-play regains per match: {T.regains_pm:.1f} ({R(tt.regains_pm, team)}; league '
                      f'{tt.regains_pm.mean():.1f}).')
    F['Q1'].insert(2, 'Most regains per 90 (outfield, ≥ 270 min): ' + ', '.join(
        f'{p} {r.regains_p90:.1f} ({r.beyond_own_pct:.0f}% beyond own third)' for p, r in rg.iterrows()) + '.')
    return F


def transition_note_context(ep, D, team, xi_overrides=None):
    """Every field available to the transition note templates: each team_table column ({box_pct:.1f},
    {box_pct.rank}, {out_lost_pct.fewest}, {xg_pm.avg:.2f}), {type[tackle].share:.0f} / .shot / .avg_share,
    {third[middle].shot:.1f}, {first[forward pass].share:.0f} / .shot / .kept / .lost, {state[winning].shot:.0f},
    {shooter[1]}, {regainer[1]}, {involved[1]}, {link[1]}, {how[pass].xg_per_shot:.3f}, {profile.directness} ('34th'),
    {profile.quadrant}, {height_profile}, {speed_profile}, {shot_profile}, {n_matches}, {n_regains}.
    List them with print(gr.note_fields(tr.transition_note_context(ep_tr, D, TEAM)))."""
    from fmptool.gamemodel import report as gr
    NV, G, ns = gr.NoteValue, gr._Group, gr._ns
    tt = team_table(ep, D); x = ep[ep.team == team]; ab = lambda r: ROLE_ABBR.get(r, r); ctx = {}
    for c in tt.columns: ctx[c] = NV(tt.at[team, c], tt[c], team)
    tb = type_table(ep, team)
    bx_t = x.groupby('third', observed=True).box.mean() * 100
    bx_l = ep.groupby('third', observed=True).box.mean() * 100
    ctx['type'] = G({k: ns(n=int(r.regains), share=NV(r.share_pct), avg_share=NV(r.league_share_pct),
                           shot=NV(r.shot_pct), avg_shot=NV(r.league_shot_pct))
                     for k, (_, r) in zip(TYPE_ORDER, tb.xs('type').iterrows())})
    ctx['third'] = G({k: ns(n=int(r.regains), share=NV(r.share_pct), avg_share=NV(r.league_share_pct),
                            shot=NV(r.shot_pct), avg_shot=NV(r.league_shot_pct), xg_per_100=NV(r.xg_per_100),
                            box=NV(bx_t.get(k, np.nan)), avg_box=NV(bx_l.get(k, np.nan)))
                      for k, (_, r) in zip(THIRDS, tb.xs('third').iterrows())})
    fa = first_action_table(ep, team).fillna(0)
    ctx['first'] = G({k: ns(n=int(r.n), share=NV(r.share_pct), avg_share=NV(r.league_share_pct), shot=NV(r.shot),
                            kept=NV(r['kept (settled attack)']), lost=NV(r.lost), box=NV(r.box))
                      for k, r in fa.iterrows()})
    st = outcome_mix(x, 'state').reindex(STATES).fillna(0)
    ctx['state'] = G({s: ns(n=int(r.n), shot=NV(r.shot), kept=NV(r['kept (settled attack)']), lost=NV(r.lost),
                            box=NV(r.box)) for s, r in st.iterrows()})
    ct = creation_table(D, team)
    ctx['how'] = G({k: ns(shots=int(r.shots), goals=int(r.goals), xg_pm=NV(r.xg_pm), xg_per_shot=NV(r.xg_per_shot),
                          avg_xg_per_shot=NV(r.league_xg_per_shot)) for k, r in ct.iterrows()})
    sh = shooters(D, team)
    ctx['shooter'] = G({i + 1: f'{p} {r.xg_p90:.2f} ({int(r.shots)} shots, xGOT {r.xgot:.1f}, {int(r.goals)} goals)'
                        for i, (p, r) in enumerate(sh.head(5).iterrows())})
    rg = regainers(D, ep, team)
    ctx['regainer'] = G({i + 1: f'{p} {r.regains_p90:.1f} ({int(r.regains)} regains, {r.beyond_own_pct:.0f}% beyond '
                                f'own third, {int(r.to_shot)} followed by a shot)'
                         for i, (p, r) in enumerate(rg.head(5).iterrows())})
    # parts: {regainer_v[1].name} {regainer_v[1].p90:.1f} p90 ({regainer_v[1].n} regains, {regainer_v[1].beyond:.0f}%
    # beyond own third, {regainer_v[1].to_shot} followed by a shot)
    ctx['regainer_v'] = G({i + 1: ns(name=p, p90=NV(r.regains_p90), n=int(r.regains), beyond=NV(r.beyond_own_pct),
                                     to_shot=int(r.to_shot)) for i, (p, r) in enumerate(rg.head(5).iterrows())})
    nw, xi, _ = network_passes(D, team, xi_overrides)
    occ = pd.concat([nw[['role', 'playerName']].set_axis(['role', 'p'], axis=1),
                     nw[['receiver_role', 'receiver']].set_axis(['role', 'p'], axis=1)])
    main = occ.groupby('role').p.agg(lambda v: v.value_counts().index[0])
    lab = lambda r: f'{ab(r)} ({bu._surname(main.get(r, ""))})'
    links = nw.groupby(['role', 'receiver_role']).size().sort_values(ascending=False).head(5)
    ctx['link'] = G({i + 1: f'{lab(a)} → {lab(b)} {n}' for i, ((a, b), n) in enumerate(links.items())})
    inv = pass_involvement(D, team)
    xi_role = {p: r for p, r in zip(xi.player, xi.role) if isinstance(p, str)}
    ctx['involved'] = G({i + 1: f'{ab(xi_role.get(p, r.position))} ({bu._surname(p)}): {r.made_p90:.1f}, '
                                f'{r.received_p90:.1f}, {r.total_p90:.1f}'
                         for i, (p, r) in enumerate(inv.head(5).iterrows())})
    pt = profile_table(ep, D); dp, tp = pt.at[team, 'directness_pct'], pt.at[team, 'threat_pct']
    q = PROFILE_QUADRANTS[('t' if tp >= 50 else 'b') + ('r' if dp >= 50 else 'l')]
    # {profile.name} = 'Controlled and dangerous' (as on the map), {profile.quadrant} = same in lower case
    ctx['profile'] = ns(directness=gr._ord(int(round(dp))), threat=gr._ord(int(round(tp))), quadrant=q.lower(), name=q)
    ctx['height_profile'] = HEIGHT_CORNERS[fn._corner(tt, team, 'regains_pm', 'regain_height')]
    ctx['speed_profile'] = SPEED_CORNERS[fn._corner(tt, team, 'gain5_m', 'box_pct')]
    ctx['shot_profile'] = VOLUME_QUALITY_CORNERS[fn._corner(tt, team, 'shots_pm', 'xg_per_shot')]
    # {funnel[box].pm:.1f} per match ({funnel[box].pm.rank}, league {funnel[box].avg:.1f}),
    # index {funnel[box].index:.0f}, {funnel[goals].diff:+.0f}% vs the league average
    f = funnel_table(ep, D); fa = f.mean()
    ctx['funnel'] = G({k: ns(pm=NV(f.at[team, k], f[k], team), avg=NV(fa[k]), index=NV(f.at[team, k] / fa[k] * 100),
                             diff=NV(f.at[team, k] / fa[k] * 100 - 100)) for k, _ in FUNNEL})
    # game-state splits that stand out (state_splits: >= STATE_MIN_PTS points and |z| >= STATE_MIN_Z vs the other
    # states): {state_first_splits} (first action), {state_outcome_splits} (outcome at 10 s)
    ctx['state_first_splits'] = _state_text(ep, team, 'first')
    ctx['state_outcome_splits'] = _state_text(ep, team, 'outcome')
    ctx['n_matches'] = int(x.match_id.nunique()); ctx['n_regains'] = len(x)
    ts_ = transition_shots(D); ts_ = ts_[ts_.team == team]
    ctx['n_shots'] = len(ts_); ctx['goals_total'] = int(ts_.goal.sum())                 # season totals, transitions
    ctx['xg_total'] = NV(ts_.xg.sum()); ctx['xgot_total'] = NV(ts_.xgot.sum())
    return ctx


def transition_chapter(ep, D, team, notes=None, xi_overrides=None):
    """Attacking Transition chapter for report.write_report. Its id is the part id, so it fills part 2: the League
    context goes on top, sections Q1..Q5 become the 2.x subsections (QUESTIONS_TRANSITION), the glossary closes it.
    notes: {'assessment': free text, 'league'|'Q1'..'Q5': markdown with {placeholders} - see
    transition_note_context}; a non-empty section note replaces that section's auto-generated findings."""
    from fmptool.gamemodel import report as gr
    if notes: notes = gr.fill_notes(notes, transition_note_context(ep, D, team, xi_overrides))
    notes = notes or {}; ctx = gr._Ctx(); F = transition_findings(ep, D, team)
    name = gc.display_name(team); tt = team_table(ep, D); logos = gr.team_logos(ep.team.unique())
    # build in page order: the first plotly figure built is the one that loads plotly.js
    sec = [('league', 'League context',
            gr._summary(F['league'], notes.get('league'))
            + gr._plotly(fig_transition_profile(ep, D, team, logos=logos), ctx)
            + gr._plotly(fig_funnel(ep, D, team), ctx)
            + gr._details('All transition metrics: value, league average, rank (1 = highest value)',
                          gr._table(with_rank(tt, team))))]
    body = {}
    body['Q1'] = (gr._plotly(fig_regain_map(ep, team), ctx)
                  + _regainer_podium(regainers(D, ep, team), name,
                                     'Who wins the ball back: open-play regains per 90 and regains followed by a shot '
                                     'within 10 s (season total in brackets); outfield players with ≥ 270 minutes')
                  + gr._plotly(fig_height_vs_volume(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_regain_types(ep, team), ctx)
                  + gr._details('Regains by type and by third: share, shot rate and xG per 100 regains vs league',
                                gr._table(type_table(ep, team).reset_index())))
    # fig_first_action and fig_outcomes_league stay available for the notebook, not in the report
    body['Q2'] = (gr._plotly(fig_first_action_mix(ep, team), ctx)
                  + gr._plotly(fig_outcomes_by_state(ep, team), ctx))
    body['Q3'] = (gr._plotly(fig_speed_vs_depth(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_by_third(ep, team), ctx))
    q4 = ['shots_pm', 'xg_per_shot', 'big_chance_pct', 'shots_in_box_pct', 'on_target_pct', 'xg_pm', 'goals_pm',
          'xg_share_pct']
    body['Q4'] = (gr._plotly(fig_volume_vs_quality(ep, D, team, logos=logos), ctx)
                  + gr._plotly(fig_shot_map(D, team), ctx)
                  + gr._plotly(fig_creation(D, team), ctx)
                  + gr._table(with_rank(tt[q4], team), 'Transition shots vs the league', digits=2)
                  + gr._details('Players: transition shooting (≥ 270 min)', gr._table(shooters(D, team), digits=2)))
    body['Q5'] = (gr._widget(transition_network_widget(D, team, xi_overrides=xi_overrides), ctx)
                  + gr._player_podium(pass_involvement(D, team), name,
                                      'Most involved in the transition passing: passes made and received per 90 '
                                      'minutes (season total in brackets); players with at least 270 league minutes'))
    sec += [(sid, t, gr._summary(F[k], notes.get(k)) + body[k]) for k, (sid, t) in QUESTIONS_TRANSITION.items()]
    return dict(id=CHAPTER_ID, title='Attacking Transition', sections=sec, ctx=ctx, intro=TRANSITION_METHOD,
                assessment=notes.get('assessment'))
