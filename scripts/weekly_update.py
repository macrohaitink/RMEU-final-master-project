"""Weekly game-model update - run from the repository root after a new game week has been downloaded:

    python scripts/weekly_update.py

1. merges a nested copy of the season folder (scraper artefact) into the season folder and deletes the copy;
2. rebuilds the data, saves a snapshot of the league-context numbers in outputs/updates/ and writes
   outputs/updates/changes_gwNN.md (what moved for TEAM since the previous snapshot + analyst-note lines quoting
   numbers);
3. archives the current report (docs/reports/model-of-play.html) in outputs/report-archive/ and rebuilds it by
   running the code cells of notebooks/gamemodel/99_report.ipynb (the notebook itself is only read, never modified).
Options: --data-root / --assets override fmptool.paths.DATA_ROOT / ASSETS_DIR (e.g. when run on another machine);
--no-report skips step 3.
"""
import argparse, glob, json, os, shutil
from pathlib import Path

from fmptool import paths

NB = paths.NOTEBOOKS / 'gamemodel' / '99_report.ipynb'
UPDATES = str(paths.UPDATES_DIR)


def notebook_code(path):
    cells = [''.join(c['source']) for c in json.load(open(path, encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
    return '\n\n'.join(c for c in cells if c.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root'); ap.add_argument('--assets'); ap.add_argument('--no-report', action='store_true')
    a = ap.parse_args()
    if a.data_root: paths.DATA_ROOT = Path(a.data_root)      # the notebook reads paths.* when its cells run
    if a.assets: paths.ASSETS_DIR = Path(a.assets)
    os.chdir(NB.parent)                                      # same working folder as in Jupyter
    ns = {'__name__': 'nb'}
    code = notebook_code(NB)
    # 1. setup cell only (paths, TEAM, SEASON) -> sync nested download before loading
    setup = code.split('D = gc.build_all')[0]
    exec(setup, ns)
    from fmptool.gamemodel import update as gu
    new = gu.sync_nested(ns['SEASON_DIR'])
    print(f'{len(new)} new match files merged from a nested download' + (': ' + ', '.join(new) if new else ''))
    # 2. full notebook = data, notes, report (report written by the notebook's own build cell)
    if not a.no_report:
        rep = [str(paths.REPORT_FILE)] if paths.REPORT_FILE.exists() else []
        os.makedirs(paths.REPORT_ARCHIVE, exist_ok=True)
        prev = gu.load_previous(UPDATES)
        n_now = len(glob.glob(os.path.join(ns['SEASON_DIR'], '*.parquet')))
        if prev is None or prev['meta']['n_matches'] < n_now:      # a re-run on the same data does not re-archive
            tag = f"gw{prev['meta']['last_week']:02d}" if prev else 'previous'
            for r in rep:
                name = os.path.basename(r).replace('.html', f'_{tag}.html')
                shutil.copy2(r, os.path.join(paths.REPORT_ARCHIVE, name))
        exec(code, ns)
    else:
        exec(code.split('NOTES_BUILDUP')[0], ns)
    D, ep, TEAM = ns['D'], ns['ep'], ns['TEAM']
    snap = gu.snapshot(D, ep, TEAM, ns.get('ep_prog'), ns.get('ep_fin'), ns.get('ep_tr'))
    prev = gu.load_previous(UPDATES, before=snap['meta']['n_matches'])
    rep_md = gu.change_report(prev, snap, TEAM)
    # hand-typed numbers in every chapter's notes ({placeholders} refill themselves and are not listed)
    head = False
    for nv, fk, title in (('NOTES_BUILDUP', 'findings_buildup', 'Build-up'),
                          ('NOTES_PROGRESSION', 'findings_progression', 'Progression'),
                          ('NOTES_FINISHING', 'findings_finishing', 'Finishing'),
                          ('NOTES_TRANSITION', 'findings_transition', 'Attacking transition')):
        notes = gu.numbers_in_notes(ns.get(nv, {}))
        if not notes:
            continue
        if not head:
            rep_md += '\n## Analyst notes quoting numbers (re-check against the new findings)\n'; head = True
        rep_md += f'\n### {title}\n'
        for k, lines in notes.items():
            rep_md += f'\n**{k}**\n' + '\n'.join(f'- {ln}' for ln in lines) + '\n'
            new_f = snap.get(fk, {}).get(k)
            if new_f: rep_md += '\n  current auto-findings:\n' + '\n'.join(f'  - {s}' for s in new_f) + '\n'
    p = gu.save_snapshot(snap, UPDATES)
    md = os.path.join(UPDATES, f"changes_gw{snap['meta']['last_week']:02d}.md")
    open(md, 'w', encoding='utf-8').write(rep_md)
    print(rep_md); print(f'\nsnapshot: {p}\nchanges: {md}')


if __name__ == '__main__':
    main()
