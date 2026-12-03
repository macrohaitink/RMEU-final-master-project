#!/usr/bin/env bash
# Rebuild the blog, check nothing private is staged, then commit and push code + website to GitHub.
# Usage (from anywhere):  scripts/publish.sh            commit message defaults to today's date
#                         scripts/publish.sh "message"
# The report itself is rebuilt by notebooks/gamemodel/99_report.ipynb or scripts/weekly_update.py,
# which write docs/reports/model-of-play.html directly.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 docs/build_blog.py            # published posts only: drafts are left out
git add -A
python3 scripts/check_commit.py || { git reset -q; exit 1; }
if git diff --cached --quiet; then
  echo "Nothing changed - repository already up to date."
  exit 0
fi
git commit -m "${1:-Update $(date +%Y-%m-%d)}"
git push
echo "Pushed. The website updates in a minute or two."
