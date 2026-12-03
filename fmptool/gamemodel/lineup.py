"""Most common XI per formation role and the main substitutes, from line-ups, substitutions and formation changes
(core.slot_segments). Roles are the formation-slot names learnt from the league (core.slot_roles)."""
from __future__ import annotations
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc

# 3-5-2 in Opta's formation 12, ordered back to front; the XI is filled in this order
ROLES_352 = [
    'goalkeeper',
    'right centre-back',
    'centre-back',
    'left centre-back',
    'right wing-back',
    'left wing-back',
    'right central midfielder',
    'defensive midfielder',
    'left central midfielder',
    'right striker',
    'left striker',
]

def role_usage(D, team):
    """Starts (in the role at kick-off) and minutes per (role, player) for one team."""
    s = D['segments']; s = s[s.team == team]
    first = s.sort_values('sec', ascending=False).drop_duplicates(['match_id', 'playerId'])  # role a starter began in
    st = s[s.starter].groupby(['match_id', 'playerId']).head(1)
    starts = st.groupby(['role', 'player']).size().rename('starts')
    mins = (s.groupby(['role', 'player']).sec.sum() / 60).rename('minutes')
    return pd.concat([starts, mins], axis=1).fillna(0).astype({'starts': int}).reset_index()

def player_usage(D, team):
    """Per player: matches played, starts, sub appearances, minutes and main role (most minutes)."""
    s = D['segments']; s = s[s.team == team]
    g = s.groupby('player')
    out = pd.DataFrame(
        {
            'apps': g.match_id.nunique(),
            'starts': s[s.starter].groupby('player').match_id.nunique(),
            'minutes': g.sec.sum() / 60,
            'main_role': s.groupby(['player', 'role'])
            .sec.sum()
            .reset_index()
            .sort_values('sec')
            .drop_duplicates('player', keep='last')
            .set_index('player')
            .role,
        }
    )
    out['starts'] = out.starts.fillna(0).astype(int); out['sub_apps'] = out.apps - out.starts
    return out.sort_values('minutes', ascending=False)

# how common_xi fills a role (default since 1 Dec 2026: main-role minutes; 'role_starts' = the rule used before)
XI_RULE = 'main_role_minutes'
XI_RULE_TEXT = {
    'main_role_minutes': 'Most league minutes among the players whose main role (most minutes) is that role',
    'role_starts': 'Most starts in each role',
}


def common_xi(D, team, roles=ROLES_352, overrides=None, by=None):
    """One player per role: overrides {role: player name} first, then by `by` (default XI_RULE) among players not yet
    picked: 'main_role_minutes' = most total minutes among the players whose main role (player_usage) is that role -
    roles that nobody has as main role fall back to 'role_starts'; 'role_starts' = most starts in the role (ties:
    minutes in the role). Returns role, player, starts and minutes in that role, how the pick was made, and the
    player's total minutes."""
    by = by or XI_RULE
    assert by in XI_RULE_TEXT, f'common_xi: by must be one of {list(XI_RULE_TEXT)}'
    ru = role_usage(D, team); pu = player_usage(D, team); overrides = overrides or {}
    picked, rows = set(), []
    for role in roles:  # overrides are reserved first so auto picks cannot take them
        if role in overrides: picked.add(overrides[role])
    for role in roles:
        cand = ru[ru.role == role].sort_values(['starts', 'minutes'], ascending=False)
        if role in overrides:
            p = overrides[role]; how = 'analyst'
        else:
            free = cand[~cand.player.isin(picked)]
            main = pu[(pu.main_role == role) & ~pu.index.isin(picked)].minutes
            if by == 'main_role_minutes' and len(main):
                p = main.idxmax(); how = 'most minutes, main role'
            else:
                p = free.player.iloc[0] if len(free) else None; how = 'most starts'
            picked.add(p)
        r = cand[cand.player == p]
        rows.append(
            dict(
                role=role,
                player=p,
                role_starts=int(r.starts.sum()),
                role_minutes=float(r.minutes.sum()),
                pick=how,
                total_minutes=float(pu.minutes.get(p, 0)),
            )
        )
    return pd.DataFrame(rows)

def substitutes(D, team, xi, n=12):
    """Most-used players outside the XI, by minutes."""
    pu = player_usage(D, team)
    return pu[~pu.index.isin(xi.player)].head(n)
