"""Step 0: loading + qualifier helper for Scoresway/Opta event parquet (one file per match)."""
from __future__ import annotations
import glob, json, os
import numpy as np, pandas as pd

def _read_one(path):
    """Returns (events DataFrame, match-meta dict). Uses pyarrow if present, else pqlite."""
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        meta = json.loads(t.schema.metadata[b'scoresway_meta'])
        return t.to_pandas(), meta
    except ImportError:
        from fmptool.common import pqlite
        cols, kv, _ = pqlite.read_table(path)
        return pd.DataFrame(cols), json.loads(kv['scoresway_meta'])

def _match_row(meta, path):
    mi, md = meta['matchInfo'], meta['liveData']['matchDetails']
    c = {x['position']: x for x in mi['contestant']}
    sc = md.get('scores', {})
    return dict(match_id=mi['id'], date=mi['date'].rstrip('Z'), week=int(mi.get('week', 0) or 0),
                home_id=c['home']['id'], home=c['home']['name'], away_id=c['away']['id'], away=c['away']['name'],
                home_ft=sc.get('ft', {}).get('home'), away_ft=sc.get('ft', {}).get('away'),
                status=md.get('matchStatus'), periods=json.dumps(md.get('period', [])),
                competition=mi['competition']['name'], season=mi['tournamentCalendar']['name'],
                file=os.path.basename(path))

def load_season(season_dir):
    """All matches in a season folder -> (events, matches)."""
    ev, ms = [], []
    for p in sorted(glob.glob(os.path.join(season_dir, '*.parquet'))):
        e, meta = _read_one(p); ev.append(e); ms.append(_match_row(meta, p))
    cols = list(ev[0].columns)
    ev = pd.concat([e.dropna(axis=1, how='all') for e in ev], ignore_index=True).reindex(columns=cols)
    return ev, pd.DataFrame(ms)

def clean_events(events):
    """Step-0 hygiene: drop deleted events (43, 84), add clock seconds `t` and parsed `ts`,
    clip the 'ball out' coordinates (-2..102) to the pitch. File order is chronological and is kept."""
    e = events[~events.typeId.isin([43, 84])].copy()
    e['t'] = e.timeMin * 60 + e.timeSec
    e['ts'] = pd.to_datetime(e.timeStamp, format='ISO8601', utc=True)
    e[['x', 'y']] = e[['x', 'y']].clip(0, 100)
    return e.reset_index(drop=True)

EVENT_TYPES = {1: 'Pass', 2: 'Offside pass', 3: 'Take-on', 4: 'Foul', 5: 'Out', 6: 'Corner awarded', 7: 'Tackle',
    8: 'Interception', 10: 'Save / block', 11: 'Claim', 12: 'Clearance', 13: 'Miss', 14: 'Post', 15: 'Attempt saved',
    16: 'Goal', 17: 'Card', 18: 'Player off', 19: 'Player on', 20: 'Player retired', 27: 'Start delay',
    28: 'End delay', 30: 'End', 32: 'Start', 34: 'Team set-up', 37: 'Collection end', 40: 'Formation change',
    41: 'Punch', 42: 'Good skill', 43: 'Deleted event', 44: 'Aerial', 45: 'Challenge', 49: 'Ball recovery',
    50: 'Dispossessed', 51: 'Error', 52: 'Keeper pick-up', 53: 'Cross not claimed', 54: 'Smother',
    55: 'Offside provoked', 56: 'Shield ball out', 57: 'Foul throw-in', 58: 'Penalty faced', 59: 'Keeper sweeper',
    60: 'Chance missed', 61: 'Ball touch', 65: 'Contentious ref decision', 68: 'Referee drop ball',
    70: 'Injury time announcement', 71: 'Coach set-up', 74: 'Blocked pass', 75: 'Delayed start',
    79: 'Coverage interruption', 80: 'Unsuccessful control (unverified label)', 81: 'Obstacle', 83: 'Attempted tackle',
    84: 'Deleted after review'}

# ---- qualifier helper -------------------------------------------------------
# name -> (qualifierId, kind): 'flag' = presence, 'num' = float value, 'str' = raw string
QUALS = {
    'long_ball': (1, 'flag'), 'cross': (2, 'flag'), 'head_pass': (3, 'flag'), 'through_ball': (4, 'flag'),
    'free_kick': (5, 'flag'), 'corner': (6, 'flag'), 'throw_in': (107, 'flag'), 'goal_kick': (124, 'flag'),
    'gk_throw': (123, 'flag'), 'chipped': (155, 'flag'), 'layoff': (156, 'flag'), 'launch': (157, 'flag'),
    'flick_on': (168, 'flag'), 'pull_back': (195, 'flag'), 'switch': (196, 'flag'), 'kick_off': (279, 'flag'),
    'end_x': (140, 'num'), 'end_y': (141, 'num'), 'length': (212, 'num'), 'angle': (213, 'num'),
    'zone': (56, 'str'),
    # shots
    'penalty': (9, 'flag'), 'own_goal': (28, 'flag'), 'head': (15, 'flag'), 'big_chance': (214, 'flag'),
    'blocked': (82, 'flag'), 'regular_play': (22, 'flag'), 'fast_break': (23, 'flag'), 'set_piece': (24, 'flag'),
    'from_corner': (25, 'flag'), 'direct_fk': (26, 'flag'), 'throw_in_set_piece': (160, 'flag'),
    'goal_mouth_y': (102, 'num'), 'goal_mouth_z': (103, 'num'), 'assisted': (29, 'flag'),
    'related_event': (55, 'num'),
    # defensive / duels
    'def_duel': (285, 'flag'), 'off_duel': (286, 'flag'), 'out_of_play': (167, 'flag'),
    'opp_related': (233, 'num'), 'foul_hand': (10, 'flag'),
    # cards / misc
    'second_yellow': (32, 'flag'), 'red': (33, 'flag'), 'yellow': (31, 'flag'),
}

def qualifier_dicts(events):
    """Series of {qualifierId: value} per event (value None for flag-type qualifiers)."""
    return events['qualifier'].map(lambda q: {} if q is None else {int(d['qualifierId']): d['value'] for d in q})

def add_qualifier_columns(events, names=None, spec=QUALS, prefix='q_'):
    """Adds one column per requested qualifier name. Flags -> bool, num -> float, str -> object."""
    qd = events['_q'] if '_q' in events else qualifier_dicts(events)
    out = events.copy(); out['_q'] = qd
    for n in (names or spec):
        qid, kind = spec[n]
        if kind == 'flag': out[prefix + n] = qd.map(lambda d: qid in d)
        elif kind == 'num': out[prefix + n] = pd.to_numeric(qd.map(lambda d: d.get(qid)), errors='coerce')
        else: out[prefix + n] = qd.map(lambda d: d.get(qid))
    return out

def qualifiers_long(events):
    """Long table: one row per (event id, qualifierId, value) - for exploring unknown qualifiers."""
    rows = [(i, t, int(d['qualifierId']), d['value']) for i, t, q in
            zip(events['id'], events['typeId'], events['qualifier']) if q is not None for d in q]
    return pd.DataFrame(rows, columns=['id', 'typeId', 'qualifierId', 'value'])
