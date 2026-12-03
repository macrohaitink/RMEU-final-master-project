# Inter 2027/28 decision tool

Final master project (RMEU). The question: what squad should Inter build for 2027/28, and within what budget?
The tool answers it in steps, starting from **how Inter play**:

1. **Data** – Opta-format event data for Serie A (not included, see below)
2. **Model of Play** – KPIs for each phase of play, measured against the other 19 teams (`fmptool.gamemodel`)
3. **Squad and coach audit** – the squad and the coach against that model *(planned)*
4. **Candidate search and ROI model** – who fits each role, and at what value *(planned)*
5. **Squad builder** – fit per euro under the wage cap *(planned)*

The results are published at the project website (GitHub Pages, served from `docs/`).

## Repository layout

```
fmptool/                 the Python package
  paths.py               where data, assets, outputs and the website live (relative to this folder)
  common/                shared: event loading (io, pqlite), pitch plots (plotting), tables, profile maps (display)
  gamemodel/             Model of Play: core, lineup, buildup, progression, finishing, att_transition, report, update
notebooks/gamemodel/     one notebook per phase (02_buildup … 05_transition) and 99_report, which builds the report
scripts/                 weekly_update.py, publish.sh, check_commit.py, start_jupyter.sh
docs/                    the website; docs/reports/model-of-play.html is the generated report
pyproject.toml           package definition and dependencies
requirements.txt         exact versions used for the 2026/27 report
```

Not in the repository (kept local, see `.gitignore`): `data/` (scraped event data, not redistributable), `assets/`
(club logos and player headshots), `outputs/` (snapshots, change notes, report archive, previews).

## Set up

Requires Python 3.10+ (the report is built with 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[notebooks]"     # installs fmptool from this folder, plus JupyterLab
nbstripout --install              # strip notebook outputs on every commit (once per clone)
```

Then, in any notebook or script:

```python
from fmptool import paths
from fmptool.gamemodel import core as gc, buildup as bu, report as gr
```

## Data

One parquet file per match in `data/scoresway_eventing_data/<League>_<season>_<id>/`, e.g.
`data/scoresway_eventing_data/Serie-A_2026-2027_…/`. The event data is not distributed with this repository.
Point the code at another location with `FMPTOOL_DATA=/path/to/folder` or `paths.DATA_ROOT = …`.
Logos and headshots are read from `assets/logos/` and `assets/players/<team name>/` when present.

## Workflow

| Task | How |
|---|---|
| Work on a phase | `scripts/start_jupyter.sh`, open `notebooks/gamemodel/0x_….ipynb` |
| Rebuild the report | run `notebooks/gamemodel/99_report.ipynb` → writes `docs/reports/model-of-play.html` |
| Weekly update | `python scripts/weekly_update.py` (archives the report; snapshot and changes in `outputs/updates/`) |
| Write a blog post | see `docs/README.md` |
| Publish | `scripts/publish.sh` (rebuilds the blog, checks nothing private is staged, commits and pushes) |

## Method notes

Definitions (possession, sequences, episodes, xG proxy, roles, …) are documented in the module docstrings and in the
glossary of each report chapter. Every number for the team is read against the rest of its league; the analysis uses
event data only (no tracking, no freeze frames), and each chapter states what its metrics cannot show.
