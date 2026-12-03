"""Where the project's folders are. Everything is relative to the repository root, so the code runs from any clone
(install with `pip install -e .` so that this file stays inside the repository).

Override a location with an environment variable (FMPTOOL_ROOT, FMPTOOL_DATA, FMPTOOL_ASSETS) or by assigning to it,
e.g. `paths.DATA_ROOT = '/elsewhere'`, before it is used.
"""
import os
from pathlib import Path


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser()


ROOT = _env('FMPTOOL_ROOT', Path(__file__).resolve().parent.parent)

# local only (git-ignored): scraped event data, third-party logos / headshots, everything the code generates
DATA_ROOT = _env('FMPTOOL_DATA', ROOT / 'data' / 'scoresway_eventing_data')     # one folder per league-season
ASSETS_DIR = _env('FMPTOOL_ASSETS', ROOT / 'assets')                            # logos/, players/<TEAM_NAME>/
OUTPUTS = ROOT / 'outputs'
UPDATES_DIR = OUTPUTS / 'updates'               # weekly snapshots (*.pkl) and change notes (changes_gwNN.md)
REPORT_ARCHIVE = OUTPUTS / 'report-archive'     # previous report versions, one per game week
PREVIEWS = OUTPUTS / 'previews'                 # single-chapter test builds from the phase notebooks

# in the repository
NOTEBOOKS = ROOT / 'notebooks'
DOCS = ROOT / 'docs'                            # the website (GitHub Pages serves this folder)
REPORT_FILE = DOCS / 'reports' / 'model-of-play.html'


def season_dir(season, league='Serie-A'):
    """Folder of one league-season inside DATA_ROOT, e.g. season_dir('2026-2027') -> .../Serie-A_2026-2027_<id>."""
    hits = sorted(Path(DATA_ROOT).glob(f'{league}_{season}_*'))
    if not hits:
        raise FileNotFoundError(f'No {league} {season} folder in {DATA_ROOT}')
    return str(hits[0])
