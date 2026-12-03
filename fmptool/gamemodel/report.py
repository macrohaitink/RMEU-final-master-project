"""Standalone HTML report for the game model. One self-contained file: interactive plotly figures (plotly.js from the
CDN, so opening it needs internet), static matplotlib figures embedded as images, tables, auto-generated findings
and optional analyst notes (markdown) per question. Nothing is written to img/.

Usage (notebook):
    from fmptool.gamemodel import report as gr
    html_path = gr.write_report(f'report/{TEAM}_game_model_{SEASON}.html', TEAM,
                                [gr.buildup_chapter(ep, D, TEAM, notes=NOTES)])
"""
from __future__ import annotations
import base64, datetime, html, io, os, re
import numpy as np, pandas as pd
from fmptool.gamemodel import core as gc
from fmptool.gamemodel import buildup as bu

# ------------------------------------------------------------------ small HTML helpers
def md(text):
    """Markdown -> HTML (mistune if installed - it ships with Jupyter - else a minimal paragraphs/bullets/bold
    fallback)."""
    if not text: return ''
    import inspect
    # drop the indentation that triple-quoted strings pick up from the code around them
    text = inspect.cleandoc(text)
    try:
        import mistune
        return mistune.html(text)
    except ImportError:
        import re
        out, items = [], []
        def flush():
            if items: out.append('<ul>' + ''.join(f'<li>{i}</li>' for i in items) + '</ul>'); items.clear()
        for block in text.strip().split('\n'):
            s = html.escape(block.strip()); s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
            if s.startswith(('- ', '* ')): items.append(s[2:])
            else:
                flush()
                if s: out.append(f'<p>{s}</p>')
        flush(); return ''.join(out)

class _Ctx:
    plotly_loaded = False

def _caption_from_title(fig):
    """Take the plotly title out of the figure and return it as (title, subtitle) plain text, so the report can show it
    in the same caption style as the tables. Title parts after '<br>' become the subtitle."""
    import re
    t = fig.layout.title.text if fig.layout.title and fig.layout.title.text else ''
    parts = [re.sub(r'<[^>]+>', '', p).strip() for p in re.split(r'<br\s*/?>', t)]
    fig.update_layout(title=dict(text=''))
    m = fig.layout.margin
    if m is None or m.t is None or m.t > 50:
        fig.update_layout(margin=dict(t=50))  # title space no longer needed (plotly default is 100)
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )  # sit directly on the white card, no inner box
    return (parts[0] if parts else ''), ' '.join(p for p in parts[1:] if p)

def _plotly(fig, ctx):
    """Embed a plotly figure with its title shown as a report caption (same style as table captions); plotly.js
    (matching the installed plotly version) is loaded once from the CDN."""
    title, sub = _caption_from_title(fig)
    cap = (f'<div class="cap">{html.escape(title)}</div>' if title else '') + (
        f'<div class="subcap">{html.escape(sub)}</div>' if sub else ''
    )
    first = not ctx.plotly_loaded; ctx.plotly_loaded = True
    from fmptool.common import plotting as gp
    return '<div class="fig">' + cap + fig.to_html(full_html=False, include_plotlyjs='cdn' if first else False,
                                                    config={'displaylogo': False, 'responsive': True},
                                                    post_script=gp.post_scripts(fig)) + '</div>'

def _widget(w, ctx):
    """Embed an interactive widget (e.g. bu.pass_network_widget) with its title as a report caption. Loads plotly.js
    from the CDN first if no plotly figure has done it yet."""
    cap = (f'<div class="cap">{html.escape(w.title)}</div>' if w.title else '') + (
        f'<div class="subcap">{html.escape(w.subtitle)}</div>' if w.subtitle else ''
    )
    js = ''
    if not ctx.plotly_loaded:
        from plotly.offline import get_plotlyjs_version
        js = f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>'
        ctx.plotly_loaded = True
    return '<div class="fig">' + cap + js + w.fragment() + '</div>'

def _mpl(fig, alt, dpi=130):
    """Embed a matplotlib figure as a PNG inside the HTML (no file written)."""
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<div class="fig"><img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}"></div>'

COLUMN_LABELS = {
    'team': 'Team',
    'league_avg': 'League avg',
    'rank_of_20': 'Rank',
    'metric': 'Metric',
    'n': 'n',
    'exits': 'Exits',
    'per_match': 'Per match',
    'opp_shots_15s': 'Opp. shots (15 s)',
    'opp_xg_15s': 'Opp. xG (15 s)',
    'opp_goals_15s': 'Opp. goals (15 s)',
    'column': 'Code',
    'exit_lane': 'Exit lane',
    'state': 'Game state',
    'start_kind': 'Episode start',
    'pressed': 'Pressed',
}

def _label(c):
    """Readable column / index names: known labels, otherwise 'snake_case_pct' -> 'Snake case %'."""
    if c is None: return ''
    c = str(c)
    if c in COLUMN_LABELS: return COLUMN_LABELS[c]
    t = c.replace('_pct', ' %').replace('_pm', ' per match').replace('_', ' ').strip()
    return t[:1].upper() + t[1:]

def _cell(v, digits):
    if v is None or (isinstance(v, float) and pd.isna(v)): return '', ''
    if isinstance(v, (bool, np.bool_)): return ('yes' if v else 'no'), ''
    if isinstance(v, (int, np.integer)): return f'{v}', 'num'
    if isinstance(v, (float, np.floating)): return f'{v:.{digits}f}', 'num'
    return html.escape(str(v)), 'txt'

VS_UP, VS_DOWN, VS_BASE = (176, 222, 186), (242, 186, 186), (251, 251, 249)   # pastel green / red, near-white

# Which way is better for each metric code (+1 higher is better, -1 lower is better, 0 = style / context: neither end
# is better, left uncoloured). Build-up codes follow bu.LEAGUE_CONTEXT_SPEC; codes not listed stay uncoloured.
METRIC_DIRECTION = {
    # build-up (bu.team_table)
    'progress_pct': 1, 'reach_final_third_pct': 1, 'lost_short_pct': -1, 'lost_short_pm': -1,
    'opp_xg_after_loss_pm': -1, 'passes_per_episode': 0, 'short_exit_pct': 0, 'went_long_pct': 0, 'gk_short_pct': 0,
    'gk_long_pct': 0, 'exit_left_pct': 0, 'exit_centre_pct': 0, 'exit_right_pct': 0, 'episodes_pm': 0,
    'pressed_pct': 0,
    # goal kicks (bu.goal_kick_table)
    'n': 0, 'short_pct': 0, 'long_pct': 0, 'mean_len_m': 0, 'long_completed_pct': 1,
    # build-up losses tables
    'per_match': -1, 'opp_shots_15s': -1, 'opp_xg_15s': -1, 'opp_goals_15s': -1,
    # progression (pg.team_table)
    'touches_pm': 0, 'sec_per_episode': 0, 'back_pct': 0, 'entry_pct': 1, 'box_after_pct': 1, 'lost_pct': -1,
    'xg_per_100': 1, 'entry_left_pct': 0, 'entry_centre_pct': 0, 'entry_right_pct': 0, 'entry_wing_pct': 0,
    'entry_short_pct': 0, 'entry_long_pct': 0, 'entry_carry_pct': 0, 'prog_pass_pm': 1, 'prog_carry_pm': 1,
}


def _vs_league_style(v, avg, rank=None, n=20, direction=1):
    """Inline background for a team value vs the league average: green = better, red = worse (pastel), given the
    metric's direction (+1 higher better, -1 lower better, 0 = neither -> no colour). Shade strength = distance of the
    rank from the middle of the table (1st / 20th = full), or the relative gap when no rank."""
    if not direction:
        return ''
    try:
        v, avg = float(v), float(avg)
    except (TypeError, ValueError):
        return ''
    if not (v == v and avg == avg) or v == avg:
        return ''
    if rank is not None and rank == rank:
        t = min(abs(float(rank) - (n + 1) / 2) / ((n - 1) / 2), 1)
    else:
        t = min(abs(v - avg) / (abs(avg) * 0.3 or 1), 1)
    t = 0.3 + 0.7 * t                                                   # any gap is visible, extremes strongest
    hi = VS_UP if (v > avg) == (direction > 0) else VS_DOWN
    rgb = ','.join(str(round(b + (h - b) * t)) for b, h in zip(VS_BASE, hi))
    return f' style="background:rgb({rgb})"'


def _table(df, caption=None, digits=1, index=True):
    """Table in the report's list style (same look as the goal-kick receiver ranking): card, full-width rows, thin
    separators, numbers in bold ink, descriptive text muted. A MultiIndex is shown as 'a → b' in one column."""
    d = df.copy()
    if 'metric' in d.columns and d.index.name == 'column':
        index = False  # with_rank tables: the description replaces the code
    if isinstance(d.index, pd.MultiIndex):
        idx_name = ' → '.join(_label(n) for n in d.index.names); idx = [' → '.join(map(str, t)) for t in d.index]
    else:
        idx_name = _label(d.index.name); idx = [str(i) for i in d.index]
    whole = {
        c
        for c in d.columns
        if pd.api.types.is_float_dtype(d[c]) and d[c].dropna().size and (d[c].dropna() % 1 == 0).all()
    }
    row_digits = (
        {k: 2 for k in df.index if 'xg' in str(k).lower()} if df.index.name == 'column' else {}
    )  # with_rank tables: xG rows at 2 decimals
    head = (f'<th>{html.escape(idx_name)}</th>' if index else '') + ''.join(
        f'<th>{html.escape(_label(c))}</th>' for c in d.columns
    )
    vs_league = 'team' in d.columns and 'league_avg' in d.columns          # with_rank tables: colour the team value
    rows = []
    for k, i in enumerate(idx):  # read each value from its own column: iterrows() would turn int columns into floats
        cells = [(f'<td class="lab">{html.escape(i)}</td>' if index else '')]
        dg = row_digits.get(df.index[k], digits)
        for c in d.columns:
            v = d[c].iat[k]
            txt, cls = _cell(
                int(v) if c in whole and pd.notna(v) else v, 2 if 'xg' in str(c).lower() else dg
            )  # count columns: no '.0'
            style = ''
            if vs_league and c == 'team':
                style = _vs_league_style(v, d['league_avg'].iat[k], d['rank_of_20'].iat[k] if 'rank_of_20' in d else None,
                                         direction=METRIC_DIRECTION.get(str(df.index[k]), 0))
            cells.append(f'<td class="{cls}"{style}>{txt}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    cap = f'<div class="cap">{html.escape(caption)}</div>' if caption else ''
    if vs_league:
        cap += ('<div class="subcap">team value: <span class="vs up">better</span> / <span class="vs down">worse</span> '
                'than the league average (the stronger the shade, the further from the middle of the ranking); '
                'uncoloured = style or context metric, where neither end is better</div>')
    return (
        f'<div class="tbl">{cap}<table class="clean"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )

def _assessment(text):
    """Free-text qualitative assessment at the top of a subsection (markdown); a muted placeholder while it is empty."""
    if text and text.strip(): return f'<div class="assess">{md(text)}</div>'
    return '<p class="pending">To be written - add it as NOTES_...[\'assessment\'] in the report notebook.</p>'

def _strip_heading(text, word):
    """Drop a leading '**Glossary**' line from a text that now gets its own heading."""
    lines = (text or '').strip().splitlines()
    return (
        '\n'.join(lines[1:]) if lines and lines[0].strip().strip('*').strip().lower() == word.lower() else (text or '')
    )

def _details(summary, body):
    return f'<details><summary>{html.escape(summary)}</summary>{body}</details>'

def _findings(items):
    return (
        '<div class="findings"><ul>'
        + ''.join(f'<li>{i}</li>' for i in items)
        + '</ul></div>'
    )

def _summary(items, note=None):
    """One findings box per section (no heading): the analyst notes (markdown) when given, otherwise the auto-generated
    findings."""
    if note and note.strip():
        return f'<div class="findings">{md(note)}</div>'
    return _findings(items)

def _notes(text):
    return f'<div class="notes"><div class="label">Analyst notes</div>{md(text)}</div>' if text else ''

def _ord(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

def _rank(series, team, high='highest', low='lowest'):
    """'3rd highest' / '2nd lowest' of a per-team Series (whichever end the team is closer to)."""
    n = len(series); r = int(series.rank(ascending=False, method='min')[team])
    k, word = (r, high) if r <= (n + 1) / 2 else (n - r + 1, low)
    return f'{word} of {n}' if k == 1 else f'{_ord(k)} {word} of {n}'

def _pct(v, d=0): return f'{v:.{d}f}%'

# ------------------------------------------------------------------ assets (logo, player portraits)
from fmptool import paths as _paths
ASSETS_DIR = str(_paths.ASSETS_DIR) if os.path.isdir(_paths.ASSETS_DIR) else None  # logos/, players/<TEAM_NAME>/

def _slug(text):
    import unicodedata, re
    t = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '-', t).strip('-')

CLUB_PREFIXES = (
    'ac',
    'as',
    'fc',
    'ssc',
    'ss',
    'us',
    'uc',
    'sc',
    'cf',
    'acf',
    'afc',
    'ssd',
)  # 'ac-milan', 'ac-monza', ...
LOGO_FILES = {  # manual overrides: {display name: file name in <assets>/logos}, e.g. {'Hellas Verona': 'verona-logo.svg'}
    'Inter Milan': 'inter-milan-logo-footylogos.svg',  # analyst preference: the standard logo, never the white / black ones
}
LOGO_VARIANTS = ('white', 'black', 'mono', 'alt', 'dark', 'light')  # colour variants: used only if no standard logo

def find_logo(team_name, assets_dir=None):
    """Logo in <assets>/logos for a team display name: LOGO_FILES override, else the first file whose name starts with
    the name ('inter-milan-logo...' for 'Inter Milan'), optionally after a club prefix ('ac-milan-logo...' for 'Milan');
    colour variants (LOGO_VARIANTS, e.g. '...-white-logo...') only when there is no standard logo.
    'milan' never matches 'inter-milan-...' because the name must start the file name (after the prefix)."""
    d = os.path.join(assets_dir or ASSETS_DIR or '', 'logos')
    if not os.path.isdir(d): return None
    if team_name in LOGO_FILES and os.path.exists(os.path.join(d, LOGO_FILES[team_name])):
        return os.path.join(d, LOGO_FILES[team_name])
    s = _slug(team_name)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(('.svg', '.png', '.jpg', '.jpeg', '.webp')))
    for pre in [''] + [p + '-' for p in CLUB_PREFIXES]:
        hits = [f for f in files if _slug(f) == pre + s or _slug(f).startswith(pre + s + '-')]
        # standard logo first: a colour variant ('inter-milan-black-logo...') sorts before 'inter-milan-logo...'
        hits.sort(key=lambda f: any(f'-{v}-' in '-' + _slug(f) + '-' for v in LOGO_VARIANTS))
        if hits: return os.path.join(d, hits[0])
    return None

def team_logos(teams, assets_dir=None):
    """{team (data name): logo path} for every team with a logo in <assets>/logos (matched on the display name)."""
    out = {}
    for t in teams:
        p = find_logo(gc.display_name(t), assets_dir)
        if p: out[t] = p
    return out

def find_portrait(player, team_name, assets_dir=None):
    """Player picture (headshot) for an Opta player name in <assets>/players/<team_name>/. Matches 'Josep Martínez' ->
    josep-martinez-..., 'M. Akanji' -> manuel-akanji-..., 'F. Esposito' -> francesco-pio-esposito-... (surname + first
    initial)."""
    d = os.path.join(assets_dir or ASSETS_DIR or '', 'players', team_name)
    if not player or not os.path.isdir(d): return None
    files = [f for f in os.listdir(d) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    s = _slug(player); parts = s.split('-')
    for f in files:                                           # full name at the start of the file name
        if _slug(f).startswith(s + '-'): return os.path.join(d, f)
    if len(parts) >= 2 and len(parts[0]) == 1:                # 'M. Akanji': initial + surname
        ini, sur = parts[0], '-'.join(parts[1:])
        for f in files:
            name = _slug(f).split('-fc-')[0].split('-inter-')[0]
            if name.startswith(ini) and (name.endswith('-' + sur) or f'-{sur}-' in name + '-'):
                return os.path.join(d, f)
    return None

def _data_uri(path, max_px=240):
    """Embed an image file: SVG as is, raster images downscaled (Pillow, installed with matplotlib)."""
    if path.lower().endswith('.svg'):
        return 'data:image/svg+xml;base64,' + base64.b64encode(open(path, 'rb').read()).decode()
    try:
        from PIL import Image
        im = Image.open(path)
        im.thumbnail((max_px, max_px))
        buf = io.BytesIO()
        im.save(buf, format='PNG', optimize=True)
        data = buf.getvalue()
    except ImportError:
        data = open(path, 'rb').read()
    return 'data:image/png;base64,' + base64.b64encode(data).decode()

_SILHOUETTE = (
    'data:image/svg+xml;base64,'
    + base64.b64encode(
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        b'<circle cx="50" cy="36" r="17" fill="#c3c2b7"/><path d="M14 100c0-22 16-38 36-38s36 16 36 38z" '
        b'fill="#c3c2b7"/></svg>'
    ).decode()
)


def _podium(
    tab,
    team_name,
    title,
    stat_col='share_pct',
    n_col='goal_kicks',
    note_col='main_receivers',
    top=3,
    exclude=('not completed',),
):
    """Top-3 cards with the headshot of each row's main player (rank 1 in the middle), remaining rows as a ranked list.
    tab: numeric table indexed by the label (e.g. receiver role) with a 'Player (n), Player (n)' column."""
    rows = [(lab, r) for lab, r in tab.iterrows() if lab not in exclude]
    tail = [(lab, r) for lab, r in tab.iterrows() if lab in exclude]
    def card(rank, lab, r):
        main = str(r[note_col]).split(' (')[0] if r[note_col] else ''
        p = find_portrait(main, team_name)
        img = _data_uri(p) if p else _SILHOUETTE
        return (
            f'<div class="pcard r{rank}"><div class="rank">{rank}</div><div class="ph"><img alt="{html.escape(main)}" '
            f'src="{img}"></div>'
            f'<div class="role">{html.escape(str(lab))}</div><div class="stat">{int(r[stat_col])}% '
            f'<span>({int(r[n_col])})</span></div>'
            f'<div class="who">{html.escape(str(r[note_col]))}</div></div>'
        )
    cards = [card(i + 1, lab, r) for i, (lab, r) in enumerate(rows[:top])]
    order = [cards[1], cards[0], cards[2]] if len(cards) == 3 else cards          # podium: 2 - 1 - 3
    lst = ''.join(
        f'<tr><td class="rk">{i + top + 1}</td><td>{html.escape(str(lab))}</td><td class="st">{int(r[stat_col])}% '
        f'({int(r[n_col])})</td>'
        f'<td class="nt">{html.escape(str(r[note_col]))}</td></tr>'
        for i, (lab, r) in enumerate(rows[top:])
    )
    lst += ''.join(
        f'<tr class="muted"><td class="rk">-</td><td>{html.escape(str(lab))}</td><td class="st">{int(r[stat_col])}% '
        f'({int(r[n_col])})</td><td class="nt"></td></tr>'
        for lab, r in tail
    )
    return (
        f'<div class="podium-wrap"><div class="cap">{html.escape(title)}</div><div '
        f'class="podium">{"".join(order)}</div>'
        f'<table class="ranklist"><tbody>{lst}</tbody></table></div>'
    )


def _player_podium(tab, team_name, title, top=3, n_list=7):
    """Player version of _podium: top-3 headshot cards (rank 1 in the middle) with passes made and received per 90
    (season total in brackets), then a ranked list with one column for each. tab: bu.pass_involvement output."""
    rows = list(tab.head(top + n_list).iterrows())
    pos = lambda r: bu.ROLE_ABBR.get(r.position, str(r.position)) if isinstance(r.position, str) else ''

    def card(rank, pl, r):
        p = find_portrait(pl, team_name)
        img = _data_uri(p) if p else _SILHOUETTE
        return (
            f'<div class="pcard r{rank}"><div class="rank">{rank}</div><div class="ph"><img alt="{html.escape(pl)}" '
            f'src="{img}"></div><div class="role">{html.escape(pl)}</div>'
            f'<div class="stat st2">{r.made_p90:.1f}<span> ({int(r.made)}) made</span></div>'
            f'<div class="stat st2">{r.received_p90:.1f}<span> ({int(r.received)}) received</span></div>'
            f'<div class="who">{html.escape(pos(r))} · {int(r.minutes)}′ · {r.total_p90:.1f} per 90 in total</div></div>'
        )

    cards = [card(i + 1, pl, r) for i, (pl, r) in enumerate(rows[:top])]
    order = [cards[1], cards[0], cards[2]] if len(cards) == 3 else cards          # podium: 2 - 1 - 3
    head = ('<tr class="hd"><td></td><td></td><td class="st">made /90 (total)</td>'
            '<td class="st">received /90 (total)</td><td class="nt">position · minutes</td></tr>')
    lst = ''.join(
        f'<tr><td class="rk">{i + top + 1}</td><td>{html.escape(pl)}</td>'
        f'<td class="st">{r.made_p90:.1f} <span class="tot">({int(r.made)})</span></td>'
        f'<td class="st">{r.received_p90:.1f} <span class="tot">({int(r.received)})</span></td>'
        f'<td class="nt">{html.escape(pos(r))} · {int(r.minutes)}′</td></tr>'
        for i, (pl, r) in enumerate(rows[top:])
    )
    return (
        f'<div class="podium-wrap"><div class="cap">{html.escape(title)}</div><div '
        f'class="podium">{"".join(order)}</div>'
        f'<table class="ranklist"><tbody>{head if lst else ""}{lst}</tbody></table></div>'
    )


# ------------------------------------------------------------------ build-up chapter
QUESTIONS_BUILDUP = {
    'Q1': 'Goal Kicks',
    'Q2': 'First Third Exit',
    'Q3': 'Reliability',
    'Q4': 'High Press Counter',
    'Q5': 'Build-Up Losses',
    'Q6': 'Passing Network',
}

def buildup_findings(ep, D, team):
    """Auto-generated, number-backed statements per question (no interpretation beyond what the numbers say)."""
    x = ep[ep.team == team]; tt = bu.team_table(ep, D); name = gc.display_name(team); F = {}
    # league context
    pt = bu.profile_table(ep, D); px, py = pt.loc[team, 'patience_pct'], pt.loc[team, 'effectiveness_pct']
    quad = bu.PROFILE_QUADRANTS[('t' if py >= 50 else 'b') + ('r' if px >= 50 else 'l')]
    F['league'] = [
        f'{name} have {len(x)} build-up episodes in {x.match_id.nunique()} matches ({tt.loc[team, "episodes_pm"]:.1f} '
        'per match, '
        f'{_rank(tt.episodes_pm, team)}; few episodes means they rarely have to restart deep, not a weakness).',
        f'Ball leaves the own third with control in {_pct(tt.loc[team, "progress_pct"])} of episodes '
        f'({_rank(tt.progress_pct, team)}); '
        f'the sequence later reaches the final third in {_pct(tt.loc[team, "reach_final_third_pct"])} '
        f'({_rank(tt.reach_final_third_pct, team)}).',
        f'{tt.loc[team, "passes_per_episode"]:.1f} passes per episode in the own third '
        f'({_rank(tt.passes_per_episode, team)}); '
        f'{_pct(tt.loc[team, "went_long_pct"])} of episodes end with a long ball ({_rank(tt.went_long_pct, team)}).',
        f'Profile map: Patience at the {px:.0f}th league percentile, Effectiveness at the {py:.0f}th - '
        f'"{quad.lower()}" side of the map.',
    ]
    # Q1 goal kicks
    gk = bu.goal_kick_table(D); gl = bu.goal_kick_lanes(D, team).drop(index='total')
    e = D['e']; g = e[(e.team == team) & (e.typeId == 1) & e.q_goal_kick]
    takers = g.playerName.value_counts().head(3); top = gl.share_pct.idxmax()
    gt = bu.goal_kick_targets(D, team, merged=False); gtr = gt.drop(index='not completed').head(4)
    F['Q1'] = [
        f'{int(gk.loc[team, "n"])} goal kicks; {_pct(gk.loc[team, "short_pct"])} end in the own third '
        f'({_rank(gk.short_pct, team)}; league average {_pct(gk.short_pct.mean())}).',
        f'{_pct(gk.loc[team, "long_pct"])} are flagged as long balls; {_pct(gk.loc[team, "long_completed_pct"])} of '
        'the long ones reach a teammate '
        f'({_rank(gk.long_completed_pct.dropna(), team)}).',
        'Landing lanes: '
        + ', '.join(f'{ln} {_pct(gl.loc[ln, "share_pct"])}' for ln in gc.LANES)
        + f'; most common: {top}.',
        'Taken by ' + ', '.join(f'{p} ({n})' for p, n in takers.items()) + '.',
        'Received by: '
        + ', '.join(f'{ro} {int(rw.goal_kicks)} ({_pct(rw.share_pct)})' for ro, rw in gtr.iterrows())
        + f'; not completed {int(gt.loc["not completed", "goal_kicks"])} '
          f'({_pct(gt.loc["not completed", "share_pct"])}).',
    ]
    # Q2 routes
    pr = x[x.progressed]; mix = pr.outcome.value_counts(normalize=True) * 100
    pairs = pr.groupby(['exit_player', 'receiver']).size().sort_values(ascending=False).head(3)
    roles = bu.player_roles(D, team).head(3)
    F['Q2'] = [
        f'Exits by lane: left {_pct(tt.loc[team, "exit_left_pct"])}, centre {_pct(tt.loc[team, "exit_centre_pct"])}, '
        f'right {_pct(tt.loc[team, "exit_right_pct"])} '
        f'(league averages {_pct(tt.exit_left_pct.mean())} / {_pct(tt.exit_centre_pct.mean())} / '
        f'{_pct(tt.exit_right_pct.mean())}).',
        'Exit type: '
        + ', '.join(f'{k} {_pct(mix.get(k, 0))}' for k in ('short pass', 'carry', 'long pass', 'second ball'))
        + '.',
        'Most frequent exit pairs: ' + '; '.join(f'{a} → {b} ({n})' for (a, b), n in pairs.items()) + '.',
        'Main build-up passers: '
        + ', '.join(f'{p} ({r.pass_share_pct:.0f}% of passes)' for p, r in roles.iterrows())
        + '.',
    ]
    # Q3 reliability by state
    om = bu.outcome_mix(x, 'state').reindex(['losing', 'drawing', 'winning']).dropna(how='all')
    lines = []
    for st, r in om.iterrows():
        small = ' - small sample' if r.n < 100 else ''
        lines.append(
            f'{st.capitalize()} (n={int(r.n)}{small}): exit short or by carry {_pct(r["short pass"] + r["carry"])}, '
            f'long-ball exit {_pct(r["long pass"])}, '
            f'lost (short or long) {_pct(r["lost long"] + r["lost short"])}'
        )
    F['Q3'] = [
        f'Controlled exit in {_pct(tt.loc[team, "progress_pct"])} of episodes ({_rank(tt.progress_pct, team)}); '
        f'short-play loss in {_pct(tt.loc[team, "lost_short_pct"], 1)} '
        f'({_rank(tt.lost_short_pct, team, "most", "fewest")}).'
    ] + [l + '.' for l in lines]
    # Q4 press response
    a, m, corr = bu.press_response(ep, D, team); rho = corr['went_long_pct']
    strength = (
        'no clear' if abs(rho) < 0.2 else 'a weak' if abs(rho) < 0.4 else 'a moderate' if abs(rho) < 0.6 else 'a strong'
    )
    direction = 'more' if rho < 0 else 'less'
    F['Q4'] = [
        f'Across {len(m)} matches there is {strength} relationship (Spearman {rho:+.2f}) between how hard the opponent '
        'presses '
        f'(season PPDA) and how often {name} end build-up with a long ball'
        + (f': they go long {direction} often against stronger pressers' if abs(rho) >= 0.2 else '')
        + (f' - with only {len(m)} matches this is not yet reliable.' if len(m) < 20 else '.'),
        f'Goal kicks alone: Spearman {corr["gk_long_pct"]:+.2f}. Match range of long-ball share: '
        f'{m.went_long_pct.min():.0f}%-{m.went_long_pct.max():.0f}%.',
        'Visible pressure (opponent attempted tackle / challenge / foul nearby) is logged in only '
        f'{_pct(tt.loc[team, "pressed_pct"], 1)} of episodes, '
        'so pressure is measured at match level; event data cannot see pressing that does not produce a duel.',
    ]
    # Q5 losses
    short = ep[ep.outcome == 'lost short']; long_ = ep[ep.outcome == 'lost long']
    def per_match(z): return z.groupby('team').size() / ep.groupby('team').match_id.nunique()
    sp, lp = per_match(short).reindex(tt.index).fillna(0), per_match(long_).reindex(tt.index).fillna(0)
    lx = x[x.lost]; shots = int((lx.opp_shot_after > 0).sum()); goals = int((lx.opp_goal_after > 0).sum())
    who = lambda k: ', '.join(f'{p} ({n})' for p, n in lx[lx.outcome == k].exit_player.value_counts().head(3).items())
    F['Q5'] = [
        f'{sp[team]:.1f} short-play losses per match ({_rank(sp, team, "most", "fewest")}) and {lp[team]:.1f} lost '
        f'long balls per match ({_rank(lp, team, "most", "fewest")}).',
        f'{shots} of {len(lx)} losses were followed by an opponent shot within {bu.LOSS_WINDOW_S:.0f} s '
        f'({lx.opp_xg_after.sum():.2f} xG), {goals} by a goal.',
        f'Short-play losses mostly by {who("lost short")}; lost long balls mostly by {who("lost long")}.',
    ]
    # Q6 passing network (own third, all players)
    pp, nodes, edges = bu.role_network(D, team, gc.THIRD1)
    lab = lambda k: f'{bu.ROLE_ABBR.get(k, k)} ({bu._surname(nodes.at[k, "player"])})'
    top = ', '.join(f'{lab(a)} → {lab(b)} {int(r.n)}' for (a, b), r in edges.head(3).iterrows())
    made = pp.groupby('role').size() / len(pp) * 100
    got = pp.groupby('receiver_role').size() / len(pp) * 100
    oth = made.drop('goalkeeper', errors='ignore').nlargest(2)
    F['Q6'] = [
        f'{len(pp)} completed open-play passes inside the own third between the 11 most played positions '
        f'({len(pp) / pp.match_id.nunique():.0f} per match).',
        f'Most frequent links (all players): {top}.',
        f'The goalkeeper makes {made.get("goalkeeper", 0):.0f}% of these passes and receives '
        f'{got.get("goalkeeper", 0):.0f}%; the next most active passers are '
        + ' and '.join(f'{lab(k)} {v:.0f}%' for k, v in oth.items()) + '.',
    ]
    return F

# ------------------------------------------------------------------ note templates
# Analyst notes may contain {placeholders} that are filled from the data every time the report is built, so the numbers
# follow each new game week while the wording stays the analyst's. Python format syntax:
#   {progress_pct:.0f}        value with a format         {progress_pct.rank}   '3rd highest of 20' / '2nd lowest of 20'
#   {lost_short_pm.fewest}    '3rd fewest of 20' / '2nd most of 20'                {exit_left_pct.avg:.0f}  league average
#   {gk_lane[L wing]:.0f}     item of a group             {link[1]}            1st item of a ranked list
# Literal braces: {{ and }}. gr.note_fields(...) lists every field with its current value.
class NoteValue:
    """A number that formats like a float and also knows its league ranking (.rank, .fewest) and average (.avg)."""

    def __init__(self, v, series=None, team=None):
        self.v, self._s, self._t = float(v), series, team

    def __format__(self, spec):
        if spec: return format(self.v, spec)
        a = abs(self.v)
        return f'{self.v:.0f}' if a >= 10 or self.v == int(self.v) else f'{self.v:.2f}' if a < 1 else f'{self.v:.1f}'

    __str__ = lambda self: self.__format__('')

    @property
    def rank(self): return _rank(self._s, self._t) if self._s is not None else ''

    @property
    def fewest(self): return _rank(self._s, self._t, 'most', 'fewest') if self._s is not None else ''

    @property
    def avg(self): return NoteValue(self._s.mean()) if self._s is not None else self

    @property
    def n(self): return len(self._s) if self._s is not None else ''


class _Group(dict):
    """dict for {group[key]} fields; ranked lists use keys 1, 2, 3 ..."""
    def __missing__(self, k): return ''


def _ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def buildup_note_context(ep, D, team):
    """Every field available to the build-up note templates (see NoteValue / note_fields)."""
    tt = bu.team_table(ep, D); x = ep[ep.team == team]; ctx = {}
    for c in tt.columns:                                            # all league-context metrics, with rank / avg
        ctx[c] = NoteValue(tt.at[team, c], tt[c], team)
    # passing network (own third, 11 most played positions)
    m = D['matches']; per = {}
    for tm in tt.index:
        pp, _, _ = bu.role_network(D, tm, gc.THIRD1)
        per[tm] = len(pp) / max(((m.home == tm) | (m.away == tm)).sum(), 1)
    per = pd.Series(per); ctx['pn_passes_pm'] = NoteValue(per[team], per, team)
    pp, nodes, edges = bu.role_network(D, team, gc.THIRD1)
    lab = lambda k: f'{bu.ROLE_ABBR.get(k, k)} ({bu._surname(nodes.at[k, "player"])})'
    ctx['link'] = _Group({i + 1: f'{lab(a)} → {lab(b)} {int(r.n)}' for i, ((a, b), r) in enumerate(edges.head(5).iterrows())})
    inv = bu.pass_involvement(D, team, gc.THIRD1)
    ctx['involved'] = _Group({i + 1: f'{p} ({r.made_p90:.1f}, {r.received_p90:.1f}, {r.total_p90:.1f})'
                              for i, (p, r) in enumerate(inv.head(5).iterrows())})
    # goal kicks
    gl = bu.goal_kick_lanes(D, team).drop(index='total')
    ctx['gk_lane'] = _Group({k: NoteValue(v) for k, v in gl.share_pct.items()})
    gk = bu.goal_kick_table(D)
    for c in gk.columns:
        if pd.api.types.is_numeric_dtype(gk[c]): ctx[f'gk_{c}'] = NoteValue(gk.at[team, c], gk[c], team)
    # first-third exit
    pr = x[x.progressed]; mix = pr.outcome.value_counts(normalize=True) * 100
    ctx['exit_type'] = _Group({k: NoteValue(mix.get(k, 0)) for k in ('short pass', 'carry', 'long pass', 'second ball')})
    roles = bu.player_roles(D, team).head(5)
    ctx['passer'] = _Group({i + 1: f'{p} ({r.pass_share_pct:.0f}% of passes)' for i, (p, r) in enumerate(roles.iterrows())})
    # reliability by game state
    om = bu.outcome_mix(x, 'state').reindex(['losing', 'drawing', 'winning'])
    ctx['state'] = _Group({st: _ns(n=int(r.n) if r.n == r.n else 0, short=NoteValue(r['short pass'] + r['carry']),
                                   long=NoteValue(r['long pass']), lost=NoteValue(r['lost long'] + r['lost short']))
                           for st, r in om.fillna(0).iterrows()})
    # build-up losses
    nm = ep.groupby('team').match_id.nunique()
    for k, key in (('lost short', 'lost_short'), ('lost long', 'lost_long')):
        s = (ep[ep.outcome == k].groupby('team').size() / nm).reindex(tt.index).fillna(0)
        ctx[f'{key}_pm'] = NoteValue(s[team], s, team)
    lx = x[x.lost]; sh = int((lx.opp_shot_after > 0).sum())
    ctx['loss'] = _ns(n=len(lx), shot=sh, shot_pct=NoteValue(sh / max(len(lx), 1) * 100),
                      xg=NoteValue(lx.opp_xg_after.sum()), goals=int((lx.opp_goal_after > 0).sum()))
    who = lambda k: ', '.join(f'{p} ({n})' for p, n in lx[lx.outcome == k].exit_player.value_counts().head(3).items())
    ctx['short_losers'], ctx['long_losers'] = who('lost short'), who('lost long')
    return ctx


def fill_notes(notes, ctx):
    """Fill the {placeholders} of every note; a note with an unknown field is shown as written, with a visible
    warning, instead of breaking the build."""
    import string, warnings
    out = {}
    for k, v in (notes or {}).items():
        if not isinstance(v, str) or '{' not in v:
            out[k] = v; continue
        try:
            out[k] = string.Formatter().vformat(v, (), ctx)
        except Exception as ex:
            warnings.warn(f'note {k!r}: could not fill {ex!r}')
            out[k] = v + f'\n\n**[template error: {html.escape(repr(ex))}]**'
    return out


def note_fields(ctx):
    """Table of the template fields and what they give now - print(gr.note_fields(gr.buildup_note_context(ep, D, TEAM)))."""
    rows = []
    for k, v in ctx.items():
        if isinstance(v, NoteValue):
            rows.append((f'{{{k}}}', format(v), v.rank, f'{v.avg}' if v._s is not None else ''))
        elif isinstance(v, _Group):
            for kk, vv in v.items(): rows.append((f'{{{k}[{kk}]}}', format(vv) if not hasattr(vv, '__dict__') or
                                                  isinstance(vv, NoteValue) else str(vars(vv)), '', ''))
        elif hasattr(v, '__dict__'):
            for kk, vv in vars(v).items(): rows.append((f'{{{k}.{kk}}}', format(vv), '', ''))
        else:
            rows.append((f'{{{k}}}', str(v), '', ''))
    return pd.DataFrame(rows, columns=['field', 'now', '.rank', '.avg']).set_index('field')


def buildup_chapter(ep, D, team, notes=None, xi_overrides=None):
    """Build-up chapter (league context + Q1-Q6). notes: {'assessment': free text shown first as 'Qualitative
    assessment', 'league'|'Q1'..'Q6': markdown}; a non-empty section note replaces that section's auto-generated
    findings. xi_overrides: analyst XI picks {role: player} (as for lineup_section) = players ticked by default in the
    passing network."""
    notes = notes or {}
    if any(isinstance(v, str) and '{' in v for v in notes.values()):      # templates -> current numbers
        notes = fill_notes(notes, buildup_note_context(ep, D, team))
    ctx = _Ctx()
    F = buildup_findings(ep, D, team)
    x = ep[ep.team == team]
    name = gc.display_name(team)
    sec = []
    sec.append(
        (
            'league',
            'League context',
            _summary(F['league'], notes.get('league')) +
            # league-context infographic left out of the report for now (still available as bu.fig_league_context in the
            # notebook)
            _plotly(bu.fig_buildup_profile(ep, D, team, logos=team_logos(ep.team.unique())), ctx)
            + _details(
                'All build-up metrics: value, league average, rank (1 = highest value)',
                _table(bu.with_rank(bu.team_table(ep, D), team)),
            ),
        )
    )
    # passing network right after the league context (key 'Q6' is only an internal id)
    sec.append(('Q6', QUESTIONS_BUILDUP['Q6'],
                _summary(F['Q6'], notes.get('Q6'))
                + _widget(bu.pass_network_widget(D, team, gc.THIRD1, xi_overrides=xi_overrides), ctx)
                + _player_podium(bu.pass_involvement(D, team, gc.THIRD1), gc.display_name(team),
                                 'Most involved in the own-third passing (keeper excluded): passes made and received '
                                 'per 90 minutes (season total in brackets), ordered by made + received per 90; '
                                 'players with at least 270 league minutes')))
    sec.append(
        (
            'Q1',
            QUESTIONS_BUILDUP['Q1'],
            _summary(F['Q1'], notes.get('Q1'))
            + _plotly(bu.fig_goal_kicks(D, team), ctx)
            + _podium(
                bu.goal_kick_targets(D, team, merged=False),
                name,
                'Who receives goal kicks: positional role at the time, % of all goal kicks (count); photo = main '
                'receiver in that role',
            )
            + _table(bu.with_rank(bu.goal_kick_table(D), team), 'Goal kicks vs the league'),
        )
    )
    pr = x[x.progressed]
    lanes = (pd.crosstab(pr.exit_lane, pr.outcome, normalize='all', margins=True, margins_name='total') * 100)
    pairs = (
        pr.groupby(['exit_player', 'receiver']).size().sort_values(ascending=False).head(12).rename('exits').to_frame()
    )
    sec.append(
        (
            'Q2',
            QUESTIONS_BUILDUP['Q2'],
            _summary(F['Q2'], notes.get('Q2'))
            + _plotly(bu.fig_exit_map(ep, D, team), ctx)
            + '<div class="row">'
            + _table(lanes, 'Exits: lane × type (% of all exits)')
            + _table(pairs, 'Most frequent exit pairs', digits=0)
            + '</div>'
            + _details('Player roles in build-up (top 16 by passes)', _table(bu.player_roles(D, team).head(16))),
        )
    )
    sec.append(('Q3', QUESTIONS_BUILDUP['Q3'],
                _summary(F['Q3'], notes.get('Q3')) + _plotly(bu.fig_outcomes_by_state(ep, team), ctx) +
                _table(bu.outcome_mix(x, 'state'), 'Outcome mix by game state (% of episodes)') +
                _table(bu.outcome_mix(x, 'start_kind'), 'Outcome mix by how the episode started (% of episodes)')))
    # 'High Press Counter' (Q4) left out of the report for now: bu.press_response / bu.fig_long_vs_press remain
    # available in the notebook
    loss_tabs = []
    for k in ('lost short', 'lost long'):
        z = ep[ep.outcome == k]; g = z.groupby('team'); n = z.groupby('team').match_id.nunique()
        tab = pd.DataFrame(
            {
                'per_match': g.size() / n,
                'opp_shots_15s': g.opp_shot_after.sum(),
                'opp_xg_15s': g.opp_xg_after.sum(),
                'opp_goals_15s': g.opp_goal_after.sum(),
            }
        )
        loss_tabs.append(_table(bu.with_rank(tab, team), f'{k.capitalize()} vs the league', digits=1))
    sec.append(('Q5', QUESTIONS_BUILDUP['Q5'],
                _summary(F['Q5'], notes.get('Q5')) + _plotly(bu.fig_losses_map(ep, D, team), ctx) +
                '<div class="row">' + ''.join(loss_tabs) + '</div>'))
    return dict(
        id='buildup', title='Build-up', sections=sec, ctx=ctx, intro=BUILDUP_METHOD, assessment=notes.get('assessment')
    )

BUILDUP_METHOD = """
**Glossary**
- **Build-up episode**: consecutive own-team actions in the own third (x < 33.3) within one possession sequence.
  Set-piece sequences
(corners, penalties, final-third free kicks, throw-ins into the box) and the first 10 s after an open-play regain are
  excluded.
- **Exit**: first controlled action beyond the own third - short pass, long pass, carry (receiver takes it ≥ 5 m over
  the line) or second ball kept.
- **Long ball**: Opta long-ball or launch flag; in this data every pass of 32 m or more is flagged, so "short" means
  under ~32 m.
- **Lanes**: right wing / right half-space / centre / left half-space / left wing, split at the box lines (y = 21.1,
  36.8, 63.2, 78.9).
- **Loss location**: where the first opponent on the ball made his action; **danger** = opponent shot within 15 s (xG
  proxy fitted on league shots, no freeze frames).
- **Pressure**: event data has no pressure events (limitation, solution requires tracking data); PPDA and logged duels
  near the ball are proxies.
- **Passing network**: completed open-play passes that start and end in the own third. Dot = a position (the 11 most
  played roles) at the average location of its passes and receptions, labelled with its most frequent player; arrow =
  passer → receiver with ≥ 5 passes that way, double arrow = both ways. Background shading = share of the selected
  players' build-up touches per zone of the own third (3 depth bands × 5 lanes), lane totals on the right. Tick
  players to rebuild network and shading from them; the default is the most common XI.
"""

# ------------------------------------------------------------------ page
CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--surface:#fcfcfb;--accent:#2a78d6;--paper:#ffffff}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--ink);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:40px 28px 80px}
header h1{font-size:30px;margin:0 0 4px}header .sub{color:var(--ink2)}
nav{margin:24px 0 8px;padding:14px 18px;background:var(--paper);border:1px solid var(--line);border-radius:10px}
nav b{display:block;margin-bottom:6px}nav a{color:var(--accent);text-decoration:none}nav ol{margin:0;padding-left:20px}
nav ol ol{list-style:none;padding-left:16px}
h2{font-size:27px;margin:56px 0 8px;padding-bottom:8px;border-bottom:3px solid var(--ink)}
h3{font-size:22px;margin:40px 0 10px;padding-bottom:4px;border-bottom:1px solid var(--line)}
h4{font-size:18px;margin:32px 0 10px}h4 .qid{color:var(--accent);margin-right:8px}
.num{color:var(--muted);font-weight:600;margin-right:10px}p.pending{color:var(--muted);font-style:italic}
nav ul.toc{margin:0;padding-left:0;list-style:none}nav ul.toc ul{list-style:none;padding-left:22px;margin:2px 0 6px}
nav ul.toc>li{margin:4px 0;font-weight:600}nav ul.toc ul li{font-weight:400}nav li.pending{color:var(--muted)}
nav li.pending i{font-size:13px}
.method{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:6px 18px;color:var(--ink2);
  font-size:14px}
.findings,.notes{border-radius:10px;padding:10px 18px;margin:10px 0 14px}
.assess{background:var(--paper);border:1px solid var(--line);border-left:4px solid var(--ink);border-radius:10px;
  padding:8px 18px;margin:10px 0 14px;font-size:15px}
.assess p,.assess li{text-align:justify;hyphens:auto}
.findings{background:#eef4fc;border-left:4px solid var(--accent)}
.notes{background:#fff8e6;border-left:4px solid #eda100}
.findings ul{margin:4px 0;padding-left:20px}
.label{font-size:12px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:var(--ink2)}
.fig{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:14px 18px 8px;margin:12px 0;
  overflow-x:auto}
.subcap{font-size:12px;color:var(--muted);margin:-2px 0 4px}
.fig img{max-width:100%;height:auto;display:block;margin:0 auto}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:stretch}.row .tbl{flex:1 1 420px;margin:0}.row{margin:12px 0}
.tbl{margin:12px 0;overflow-x:auto;background:var(--paper);border:1px solid var(--line);border-radius:10px;
  padding:14px 18px}
.cap{font-weight:600;font-size:13px;color:var(--ink2);margin-bottom:6px}
table{border-collapse:collapse;font-size:14px}
table.clean{width:100%}
table.clean th{text-align:left;font-size:12px;font-weight:600;color:var(--muted);padding:4px 10px 6px;
  border-bottom:1px solid var(--line);white-space:nowrap}
table.clean td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
table.clean tr:last-child td{border-bottom:none}table.clean td.lab{color:var(--ink)}
table.clean td.num{font-weight:700;white-space:nowrap;color:var(--ink)}
table.clean td.txt{color:var(--ink2)}
details{margin:10px 0}summary{cursor:pointer;color:var(--accent);font-weight:600}
details.sub{margin:0}
details.sub>summary{list-style:none;color:inherit;font-weight:inherit;display:block}
details.sub>summary::-webkit-details-marker{display:none}
details.sub>summary h3{display:flex;align-items:baseline}
details.sub>summary h3::after{content:'\\25BE';margin-left:auto;font-size:18px;color:var(--muted);transition:transform .15s}
details.sub:not([open])>summary h3::after{transform:rotate(-90deg)}
details.sub>summary:hover h3::after{color:var(--accent)}
footer{margin-top:60px;color:var(--muted);font-size:13px}
.xi-wrap{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:12px 0}
.xi-pitch{position:relative;width:min(100%,560px);aspect-ratio:68/105;margin:10px auto 8px;background:#f6f8f4;
  border-radius:6px}
.xi-pitch .pitchlines{position:absolute;inset:0;width:100%;height:100%}
.xi-card{position:absolute;transform:translate(-50%,-50%);text-align:center;width:112px}
.xi-card .ph{width:62px;height:62px;margin:0 auto;border-radius:50%;overflow:hidden;
  background:linear-gradient(180deg,#eef4fc,#dfe9f7);border:3px solid #fff;box-shadow:0 0 0 1px var(--line)}
.xi-card .ph img{width:100%;height:100%;object-fit:cover;display:block}
.xi-card .nm{font-weight:700;font-size:13px;margin-top:3px;line-height:1.15;text-shadow:0 0 3px #fff,0 0 3px #fff}
.xi-card .mt{font-size:11px;color:var(--ink2);text-shadow:0 0 3px #fff,0 0 3px #fff}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:24px}
header .logo{width:84px;height:84px;flex:none}
.pcard .stat.st2{font-size:21px}.pcard .stat.st2 span{font-size:12px}
.ranklist td .tot{font-weight:400;color:var(--muted)}
.ranklist td.st{padding-right:26px;white-space:nowrap}
.subcap .vs{padding:0 5px;border-radius:3px;color:var(--ink)}.subcap .vs.up{background:rgb(176,222,186)}
.subcap .vs.down{background:rgb(242,186,186)}
.ranklist tr.hd td{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;padding-bottom:2px}
.podium-wrap{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:12px 0}
.podium{display:flex;justify-content:center;align-items:flex-start;gap:36px;margin:10px 0 6px}
.pcard{position:relative;text-align:center;width:210px}.pcard.r1{width:230px}.pcard.r2,.pcard.r3{margin-top:34px}
.pcard .ph{width:136px;height:136px;margin:0 auto;border-radius:50%;overflow:hidden;
  background:linear-gradient(180deg,#eef4fc,#dfe9f7);border:3px solid #fff;box-shadow:0 0 0 1px var(--line)}
.pcard.r1 .ph{width:170px;height:170px;box-shadow:0 0 0 2px var(--accent)}
.pcard .ph img{width:100%;height:100%;object-fit:cover;display:block}
.pcard .rank{position:absolute;top:2px;left:calc(50% - 68px);background:var(--accent);color:#fff;font-weight:700;
  border-radius:50%;width:28px;height:28px;line-height:28px;font-size:14px;z-index:1;border:2px solid #fff}
.pcard.r1 .rank{left:calc(50% - 85px)}
.pcard .role{font-weight:700;margin-top:10px;text-transform:capitalize}
.pcard .stat{font-size:26px;font-weight:700;color:var(--accent);line-height:1.1}
.pcard .stat span{font-size:15px;color:var(--ink2);font-weight:600}
.pcard .who{font-size:12px;color:var(--ink2);margin-top:2px}
.ranklist{width:100%;margin-top:12px}.ranklist td{text-align:left}.ranklist td:nth-child(2){text-transform:capitalize}
.ranklist td.rk{width:32px;color:var(--muted);font-weight:700}
.ranklist td.st{font-weight:700;white-space:nowrap;width:110px}.ranklist td.nt{color:var(--ink2)}
.ranklist tr.muted td{color:var(--muted)}
@media print{.fig{break-inside:avoid}details{display:block}}
"""

# ------------------------------------------------------------------ most common XI (vertical pitch) + substitutes
# screen position (% of pitch width from the left, % of height from the top) per role; the team attacks upwards
XI_POSITIONS = {
    'goalkeeper': (50, 91),
    'right centre-back': (75, 75),
    'centre-back': (50, 75),
    'left centre-back': (25, 75),
    'right-back': (86, 70),
    'left-back': (14, 70),
    'right wing-back': (88, 49),
    'left wing-back': (12, 49),
    'defensive midfielder': (50, 57),
    'right central midfielder': (71, 41),
    'left central midfielder': (29, 41),
    'central midfielder': (50, 43),
    'attacking midfielder': (50, 30),
    'right midfielder': (86, 42),
    'left midfielder': (14, 42),
    'right winger': (85, 22),
    'left winger': (15, 22),
    'right forward': (68, 22),
    'left forward': (32, 22),
    'right striker': (64, 13),
    'left striker': (36, 13),
    'striker': (50, 12),
}
_PITCH_SVG = (
    '<svg class="pitchlines" viewBox="0 0 68 105" preserveAspectRatio="none"><g fill="none" stroke="#c3c2b7" '
    'stroke-width="0.35">'
    '<rect x="0.5" y="0.5" width="67" height="104"/><line x1="0.5" y1="52.5" x2="67.5" y2="52.5"/><circle cx="34" '
    'cy="52.5" r="9.15"/>'
    '<rect x="13.84" y="0.5" width="40.32" height="16.5"/><rect x="24.84" y="0.5" width="18.32" height="5.5"/>'
    '<rect x="13.84" y="88" width="40.32" height="16.5"/><rect x="24.84" y="99" width="18.32" height="5.5"/>'
    '<path d="M26.7 17 A9.15 9.15 0 0 0 41.3 17"/><path d="M26.7 88 A9.15 9.15 0 0 1 41.3 88"/></g></svg>'
)

def lineup_section(D, team, overrides=None, n_subs=12):
    """'Most common XI' report section: vertical pitch with headshots (one card per role, filled by gl.common_xi's
    rule - gl.XI_RULE - unless overridden by an analyst pick); each card shows the player's actual league starts
    and minutes in any position. The most-used players outside the XI follow as a list without photos."""
    from fmptool.gamemodel import lineup as gl
    name = gc.display_name(team)
    xi = gl.common_xi(D, team, overrides=overrides); subs = gl.substitutes(D, team, xi, n=n_subs)
    pu = gl.player_usage(D, team)          # actual league starts and minutes, whatever the position
    n_matches = D['segments'].query('team == @team').match_id.nunique()
    cards = []
    for _, r in xi.iterrows():
        if not r.player: continue
        x, y = XI_POSITIONS.get(r.role, (50, 50)); p = find_portrait(r.player, name)
        cards.append(
            f'<div class="xi-card" style="left:{x}%;top:{y}%"><div class="ph"><img alt="{html.escape(r.player)}" '
            f'src="{_data_uri(p) if p else _SILHOUETTE}"></div>'
            f'<div class="nm">{html.escape(r.player)}</div><div class="mt">{int(pu.starts.get(r.player, 0))} starts · '
            f'{pu.minutes.get(r.player, 0):.0f}\'</div></div>'
        )
    picks = xi[xi.pick == 'analyst']
    note = (
        (
            f'{gl.XI_RULE_TEXT[gl.XI_RULE]}, except analyst picks: '
            + ', '.join(f'{p} ({ro})' for p, ro in zip(picks.player, picks.role))
            + '.'
        )
        if len(picks)
        else f'{gl.XI_RULE_TEXT[gl.XI_RULE]}.'
    )
    sub_tab = subs[['main_role', 'apps', 'starts', 'sub_apps', 'minutes']].rename(
        columns={
            'main_role': 'Main role',
            'apps': 'Apps',
            'starts': 'Starts',
            'sub_apps': 'From bench',
            'minutes': "Minutes",
        }
    )
    sub_tab.index.name = 'Player'
    body = (
        f'<div class="xi-wrap"><div class="cap">Most common XI · 3-5-2 · season starts and minutes in all '
        f'positions ({n_matches} league matches)</div>'
        f'<div class="xi-pitch">{_PITCH_SVG}{"".join(cards)}</div><div class="subcap">{html.escape(note)}</div></div>'
        + _table(sub_tab, 'Main alternatives: most minutes outside the XI', digits=0)
    )
    return dict(id='xi', title='Most common XI', html=body)

# Report outline: (part id, part title, [(subsection id, subsection title), ...]). A built chapter is placed in the
# subsection whose id matches chapter['id']; subsections (and parts) with no built chapter are listed with a 'not
# analysed yet' note.
REPORT_STRUCTURE = [
    (
        'attacking-organisation',
        'Attacking Organisation',
        [('buildup', 'Build-up'), ('progression', 'Progression'), ('finishing', 'Finishing')],
    ),
    (  # one chapter fills the whole part: its sections with these ids become the 2.x subsections
        'attacking-transition',
        'Attacking Transition',
        [
            ('at-regains', 'Winning the Ball'),
            ('at-counter', 'Counter or Control'),
            ('at-speed', 'Speed and Depth'),
            ('at-chances', 'Chance Quality'),
            ('at-network', 'Passing Network'),
        ],
    ),
    ('defensive-organisation', 'Defensive Organisation', []),
    ('defensive-transition', 'Defensive Transition', []),
    ('set-pieces', 'Set Pieces', []),
]

# collapsible x.y subsections: a link (contents, anchors) into a collapsed one opens it first; reopening re-lays out
# the charts; printing opens everything
_COLLAPSE_JS = """
(function(){
  function openFor(id){
    var el = id && document.getElementById(decodeURIComponent(id)); if (!el) return;
    var d = el.closest('details.sub');
    if (d && !d.open){ d.open = true; setTimeout(function(){ el.scrollIntoView(); }, 0); }
  }
  document.addEventListener('click', function(ev){
    var a = ev.target.closest && ev.target.closest('a[href^="#"]'); if (a) openFor(a.getAttribute('href').slice(1));
  });
  window.addEventListener('hashchange', function(){ openFor(location.hash.slice(1)); });
  if (location.hash) openFor(location.hash.slice(1));
  document.querySelectorAll('details.sub').forEach(function(d){
    d.addEventListener('toggle', function(){ if (d.open) window.dispatchEvent(new Event('resize')); });
  });
  window.addEventListener('beforeprint', function(){
    document.querySelectorAll('details.sub').forEach(function(d){ d.open = true; });
  });
})();
"""


def write_report(path, team, chapters, title=None, logo=None, structure=None, front=None):
    """Write the standalone HTML report and return its path. chapters: built chapters (e.g. [buildup_chapter(...)]),
    placed into `structure` (default REPORT_STRUCTURE) by their id. front: sections shown before the outline (e.g.
    [lineup_section(D, TEAM, ...)]). logo: image path; default = find_logo(display name) in ASSETS_DIR/logos."""
    structure = structure or REPORT_STRUCTURE
    name = gc.display_name(team)
    title = title or f'{name} game model'
    built = {ch['id']: ch for ch in chapters}
    known = {sid for _, _, subs in structure for sid, _ in subs} | {pid for pid, _, _ in structure}
    extra = [ch for ch in chapters if ch['id'] not in known]            # chapters not in the outline go at the end
    if extra: structure = list(structure) + [('other', 'Other', [(ch['id'], ch['title']) for ch in extra])]
    toc, body = [], []
    for fr in front or []:  # unnumbered sections before the outline, e.g. lineup_section(...)
        toc.append(f'<li><a href="#{fr["id"]}">{html.escape(fr["title"])}</a></li>')
        body.append(f'<section id="{fr["id"]}" class="part"><h2>{html.escape(fr["title"])}</h2>{fr["html"]}</section>')
    for pi, (pid, ptitle, subs) in enumerate(structure, 1):
        sub_toc = []
        body.append(f'<section id="{pid}" class="part"><h2><span class="num">{pi}</span>{html.escape(ptitle)}</h2>')
        pch, psecs = built.get(pid), {}  # a chapter with the part's id fills the whole part (e.g. Attacking Transition)
        if pch is not None:  # its sections whose id is a subsection id become x.y; the others go on top, glossary last
            psecs = {qid: content for qid, _, content in pch['sections']}
            sub_ids = {sid for sid, _ in subs}
            top = [('assessment', 'Qualitative assessment', _assessment(pch.get('assessment')))]
            top += [sec for sec in pch['sections'] if sec[0] not in sub_ids]
            for qid, t, content in top:
                sub_toc.append(f'<li><a href="#{pid}-{qid}">{html.escape(t)}</a></li>')
                body.append(f'<section id="{pid}-{qid}"><h4>{html.escape(t)}</h4>{content}</section>')
        if not subs and pch is None: body.append('<p class="pending">Not analysed yet.</p>')
        for si, (sid, stitle) in enumerate(subs, 1):
            num = f'{pi}.{si}'; ch = built.get(sid)
            if ch is None and sid in psecs:  # subsection = one section of the part-level chapter
                sub_toc.append(f'<li><a href="#{sid}"><span class="num">{num}</span>{html.escape(stitle)}</a></li>')
                body.append(
                    f'<section id="{sid}" class="chapter"><details class="sub" open><summary><h3><span class="num">'
                    f'{num}</span>{html.escape(stitle)}</h3></summary>{psecs[sid]}</details></section>'
                )
                continue
            if ch is None:
                sub_toc.append(
                    f'<li class="pending"><span class="num">{num}</span>{html.escape(stitle)} <i>(not analysed '
                    'yet)</i></li>'
                )
                body.append(
                    f'<section id="{sid}" class="chapter"><details class="sub" open><summary><h3><span '
                    f'class="num">{num}</span>{html.escape(stitle)}</h3></summary><p class="pending">Not analysed '
                    'yet.</p></details></section>'
                )
                continue
            # order inside a subsection: qualitative assessment (free text) -> analysis sections -> glossary
            secs = [('assessment', 'Qualitative assessment', _assessment(ch.get('assessment')))] + list(ch['sections'])
            if ch.get('intro'):
                secs.append(
                    ('glossary', 'Glossary', f'<div class="method">{md(_strip_heading(ch["intro"], "Glossary"))}</div>')
                )
            q_toc = ''.join(f'<li><a href="#{sid}-{qid}">{html.escape(t)}</a></li>' for qid, t, _ in secs)
            sub_toc.append(
                f'<li><a href="#{sid}"><span class="num">{num}</span>{html.escape(stitle)}</a><ul>{q_toc}</ul></li>'
            )
            body.append(  # x.y subsections collapse on a click on their heading (open by default)
                f'<section id="{sid}" class="chapter"><details class="sub" open><summary><h3><span class="num">{num}'
                f'</span>{html.escape(stitle)}</h3></summary>'
            )
            for qid, t, content in secs:
                body.append(f'<section id="{sid}-{qid}"><h4>{html.escape(t)}</h4>{content}</section>')
            body.append('</details></section>')
        if pch is not None and pch.get('intro'):
            sub_toc.append(f'<li><a href="#{pid}-glossary">Glossary</a></li>')
            body.append(
                f'<section id="{pid}-glossary"><h4>Glossary</h4><div class="method">'
                f'{md(_strip_heading(pch["intro"], "Glossary"))}</div></section>'
            )
        body.append('</section>')
        toc.append(
            f'<li><a href="#{pid}"><span class="num">{pi}</span>{html.escape(ptitle)}</a>'
            + (f'<ul>{"".join(sub_toc)}</ul>' if sub_toc else '')
            + '</li>'
        )
    stamp = datetime.date.today().isoformat()
    lp = logo if logo is not None else find_logo(name)
    logo_html = f'<img class="logo" alt="{html.escape(name)} logo" src="{_data_uri(lp)}">' if lp else ''
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(gc.titled(title))}</title><style>{CSS}</style></head><body><main>
<header><div><h1>{html.escape(title)}</h1>
<div class="sub">{html.escape(gc.SEASON_LABEL or '')} · event data (Opta via Scoresway) ·
generated {stamp}</div></div>
{logo_html}</header>
<nav><b>Contents</b><ul class="toc">{''.join(toc)}</ul></nav>
{''.join(body)}
<script>{_COLLAPSE_JS}</script>
<footer>Interactive charts: hover for match and clock, click legend entries to hide or isolate,
drag to zoom, double-click to reset.
Charts need an internet connection to load plotly.js.</footer></main></body></html>"""
    # each chapter tracks plotly.js loading on its own, so later chapters add the CDN tag again; a second copy of
    # plotly.js replaces the first and breaks interactivity of the charts the first copy created -> keep the first only
    tags = re.findall(r'<script[^>]*src="https://cdn\.plot\.ly/[^"]+"[^>]*></script>', page)
    for t in tags[1:]:
        i = page.rfind(t)
        page = page[:i] + page[i + len(t):]
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f: f.write(page)
    return path
