"""Safety check before publishing to the public repository: looks at the staged files (git add) and refuses when
a notebook still has outputs, when data / third-party files are staged, or when a file is very large.
Run by scripts/publish.sh; can also be run on its own:  python3 scripts/check_commit.py"""
import json
import subprocess
import sys

BLOCKED_DIRS = ('data/', 'assets/', 'outputs/', 'scoresway_app/', 'MoP/', 'site/')
BLOCKED_EXT = ('.parquet', '.pkl', '.pickle', '.feather', '.xlsx', '.docx', '.pdf', '.pages', '.zip', '.tgz')
MAX_MB = 25


def git(*args):
    return subprocess.run(['git', *args], capture_output=True, check=True).stdout


def main():
    staged = git('diff', '--cached', '--name-only', '--diff-filter=AM', '-z').decode().split('\0')
    problems = []
    for path in filter(None, staged):
        if path.startswith(BLOCKED_DIRS) or path.lower().endswith(BLOCKED_EXT):
            problems.append(f'{path}: data or third-party file - must stay local')
            continue
        blob = git('show', f':{path}')
        if len(blob) > MAX_MB * 1e6:
            problems.append(f'{path}: {len(blob) / 1e6:.0f} MB - too large for the repository')
        if path.endswith('.ipynb'):
            nb = json.loads(blob)
            n = sum(bool(c.get('outputs')) for c in nb.get('cells', []) if c.get('cell_type') == 'code')
            if n:
                problems.append(f'{path}: {n} cells still have outputs - run `nbstripout --install`, then stage again')
    if problems:
        print('Not published - fix these first (nothing was committed):')
        print('\n'.join(f'  - {p}' for p in problems))
        print('Unstage everything with:  git reset')
        sys.exit(1)
    print(f'check_commit: {len([p for p in staged if p])} staged files OK')


if __name__ == '__main__':
    main()
