"""Weekly update: sync newly downloaded matches, snapshot the league-context numbers, compare with the previous
snapshot and list what changed significantly for TEAM (build-up first; progression too when progression exists).

    from fmptool.gamemodel import update as gu
    gu.sync_nested(SEASON_DIR)                       # new download landed in a nested copy of the season folder?
    D = gc.build_all(SEASON_DIR); ep = bu.buildup_episodes(D)
    snap = gu.snapshot(D, ep, TEAM)                  # dict of DataFrames
    prev = gu.load_previous('updates')               # last saved snapshot (None the first time)
    print(gu.change_report(prev, snap, TEAM))         # markdown
    gu.save_snapshot(snap, 'updates')
"""
from __future__ import annotations
import glob, os, pickle, re, shutil
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc, buildup as bu

RANK_MOVE = 3          # a rank move of >= 3 places (of 20) is flagged
SD_MOVE = 0.5          # ... or a change of >= 0.5 league standard deviations
PCT_MOVE = 10          # profile percentile move (0-100) flagged


# ------------------------------------------------------------------ data
def sync_nested(season_dir, remove=True):
    """The scraper sometimes extracts a new download into a nested copy of the season folder
    (season_dir/<same name>/). Merge it: every file of the nested copy (the newer download) is copied over / into
    season_dir, checked byte for byte, and - when remove=True and every file matched - the nested copy is deleted, so
    the season is never stored twice. Returns the names of match files that were new to season_dir."""
    import filecmp
    added = []
    for sub in glob.glob(os.path.join(season_dir, '*', '')):
        files = [p for p in glob.glob(os.path.join(sub, '*')) if os.path.isfile(p)]
        if not any(p.endswith('.parquet') for p in files):
            continue
        for p in files:
            dst = os.path.join(season_dir, os.path.basename(p))
            if p.endswith('.parquet') and not os.path.exists(dst): added.append(os.path.basename(p))
            shutil.copy2(p, dst)
        ok = all(filecmp.cmp(p, os.path.join(season_dir, os.path.basename(p)), shallow=False) for p in files)
        if remove and ok and not [d for d in glob.glob(os.path.join(sub, '*')) if os.path.isdir(d)]:
            shutil.rmtree(sub)
    return sorted(added)


# ------------------------------------------------------------------ snapshot
def _ranked(tab):
    """Long table: metric value per team + rank (1 = highest value) + league mean / sd."""
    out = []
    for c in tab.columns:
        s = tab[c].astype(float)
        out.append(pd.DataFrame({'metric': c, 'team': s.index, 'value': s.values,
                                 'rank': s.rank(ascending=False, method='min').values,
                                 'league_avg': s.mean(), 'league_sd': s.std(ddof=0)}))
    return pd.concat(out, ignore_index=True)


def _findings(f, ep, D, team):
    """A chapter's auto findings for the snapshot; findings are a convenience - never block the update."""
    try:
        return f(ep, D, team)
    except Exception as ex:
        return {'error': [repr(ex)]}


def snapshot(D, ep, team, ep_prog=None, ep_fin=None, ep_tr=None):
    m = D['matches']
    snap = dict(
        meta=dict(n_matches=len(m), last_date=str(m.date.max()), last_week=int(m.week.max()),
                  team_matches=int(((m.home == team) | (m.away == team)).sum())),
        buildup=_ranked(bu.team_table(ep, D)),
        buildup_profile=bu.profile_table(ep, D),
        goal_kicks=_ranked(bu.goal_kick_table(D)),
        pass_network=_ranked(bu.pass_network_league(D, gc.THIRD1)),
    )
    try:
        from fmptool.gamemodel import report as gr
        snap['findings_buildup'] = gr.buildup_findings(ep, D, team)
    except Exception as ex:                       # findings are a convenience - never block the update
        snap['findings_buildup'] = {'error': [repr(ex)]}
    try:
        from fmptool.gamemodel import progression as pg
        ep_prog = ep_prog if ep_prog is not None else pg.progression_episodes(D)
        snap['progression'] = _ranked(pg.team_table(ep_prog, D))
        snap['progression_profile'] = pg.profile_table(ep_prog, D)
        snap['findings_progression'] = _findings(pg.progression_findings, ep_prog, D, team)
    except ImportError:
        pass
    try:
        from fmptool.gamemodel import finishing as fn
        ep_fin = ep_fin if ep_fin is not None else fn.finishing_episodes(D)
        snap['finishing'] = _ranked(fn.team_table(ep_fin, D))
        snap['finishing_profile'] = fn.profile_table(ep_fin, D)
        snap['findings_finishing'] = _findings(fn.finishing_findings, ep_fin, D, team)
    except ImportError:
        pass
    try:
        from fmptool.gamemodel import att_transition as tr
        ep_tr = ep_tr if ep_tr is not None else tr.transition_episodes(D)
        snap['transition'] = _ranked(tr.team_table(ep_tr, D))
        snap['transition_profile'] = tr.profile_table(ep_tr, D)
        snap['findings_transition'] = _findings(tr.transition_findings, ep_tr, D, team)
    except ImportError:
        pass
    return snap


def save_snapshot(snap, folder='updates'):
    os.makedirs(folder, exist_ok=True)
    mt = snap['meta']
    path = os.path.join(folder, f"snapshot_gw{mt['last_week']:02d}_{mt['n_matches']}m.pkl")
    pickle.dump(snap, open(path, 'wb'))
    return path


def load_previous(folder='updates', before=None):
    """Most recent snapshot in `folder` (by match count), optionally with fewer matches than `before`."""
    snaps = []
    for p in glob.glob(os.path.join(folder, 'snapshot_*.pkl')):
        s = pickle.load(open(p, 'rb'))
        if before is None or s['meta']['n_matches'] < before:
            snaps.append(s)
    return max(snaps, key=lambda s: s['meta']['n_matches']) if snaps else None


# ------------------------------------------------------------------ compare
def compare(prev, new, team, key):
    """Team rows of one ranked table: old / new value and rank, change in league SDs, flag."""
    a = prev[key]; b = new[key]
    a = a[a.team == team].set_index('metric'); b = b[b.team == team].set_index('metric')
    t = pd.DataFrame({'old': a.value, 'new': b.value, 'rank_old': a['rank'], 'rank_new': b['rank'],
                      'league_avg': b.league_avg, 'sd': b.league_sd}).dropna(subset=['new'])
    t['delta'] = t.new - t.old
    t['delta_sd'] = t.delta / t.sd.replace(0, np.nan)
    t['rank_move'] = t.rank_old - t.rank_new            # + = moved up (towards highest value)
    t['flag'] = (t.rank_move.abs() >= RANK_MOVE) | (t.delta_sd.abs() >= SD_MOVE) | (
        (t.rank_old.isin([1, 20]) | t.rank_new.isin([1, 20])) & (t.rank_old != t.rank_new))
    return t


def compare_profile(prev, new, team, key):
    a, b = prev[key].loc[team], new[key].loc[team]
    out = pd.DataFrame({'old': a, 'new': b})
    out['delta'] = out.new - out.old
    return out


def _quadrant(pct_x, pct_y):
    return ('t' if pct_y >= 50 else 'b') + ('r' if pct_x >= 50 else 'l')


def change_report(prev, new, team, labels=None):
    """Markdown summary of what moved for `team` between two snapshots."""
    labels = labels or bu.METRIC_LABELS
    if prev is None:
        return 'No previous snapshot - this one becomes the baseline.'
    pm, nm = prev['meta'], new['meta']
    L = [f"# Update: GW{pm['last_week']} ({pm['n_matches']} matches) -> GW{nm['last_week']} ({nm['n_matches']} matches)",
         f"{gc.display_name(team)} matches: {pm['team_matches']} -> {nm['team_matches']}. "
         f"Flag = rank move >= {RANK_MOVE}, change >= {SD_MOVE} league SD, or entering / leaving 1st / 20th.", '']
    for key, title in (('buildup', 'Build-up (league context)'), ('goal_kicks', 'Goal kicks'),
                       ('pass_network', 'Passing network (own third)'), ('progression', 'Progression'),
                       ('finishing', 'Finishing'), ('transition', 'Attacking transition')):
        if key not in prev or key not in new:
            continue
        t = compare(prev, new, team, key)
        f = t[t.flag]
        L.append(f'## {title}: {len(f)} of {len(t)} metrics flagged')
        for mtr, r in f.iterrows():
            L.append(f"- **{mtr}**: {r.old:.2f} -> {r.new:.2f} ({r.delta_sd:+.1f} SD), rank {int(r.rank_old)} -> "
                     f"{int(r.rank_new)} (league avg {r.league_avg:.2f})")
        L.append('')
    for key, nmx, nmy in (('buildup_profile', 'patience', 'effectiveness'),
                          ('finishing_profile', 'width', 'threat'),
                          ('transition_profile', 'directness', 'threat')):
        if key in prev and key in new:
            p = compare_profile(prev, new, team, key)
            qa = _quadrant(p.at[f'{nmx}_pct', 'old'], p.at[f'{nmy}_pct', 'old'])
            qb = _quadrant(p.at[f'{nmx}_pct', 'new'], p.at[f'{nmy}_pct', 'new'])
            L.append(f"## Profile map: {nmx} percentile {p.at[f'{nmx}_pct', 'old']:.0f} -> "
                     f"{p.at[f'{nmx}_pct', 'new']:.0f}, {nmy} {p.at[f'{nmy}_pct', 'old']:.0f} -> "
                     f"{p.at[f'{nmy}_pct', 'new']:.0f}" + (f' - QUADRANT CHANGE {qa} -> {qb}' if qa != qb else ''))
            L.append('')
    return '\n'.join(L)


# ------------------------------------------------------------------ analyst notes
STAT_RE = re.compile(r'\d+(?:\.\d+)?\s?%|\d+\.\d+|\b\d+(?:st|nd|rd|th)\b')


def numbers_in_notes(notes):
    """Lines of the analyst notes that quote numbers (to re-check after an update): {section: [lines]}."""
    out = {}
    for k, v in (notes or {}).items():
        # {placeholders} (e.g. {box_pct:.0f}) refill themselves at build time, and plain whole numbers are mostly
        # definitions ('>= 270 min', 'within 15 s', 'Zone 14'): flag only hand-typed statistics - a percentage, a
        # decimal or a rank ('12%', '0.31', '3rd')
        lines = [re.sub(r'\s+', ' ', ln).strip(' -') for ln in str(v).splitlines()
                 if STAT_RE.search(re.sub(r'\{[^{}]*\}', '', ln))]
        if lines: out[k] = lines
    return out
