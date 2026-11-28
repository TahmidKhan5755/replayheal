#!/usr/bin/env bash
# One-time setup: Python deps, Chromium for Playwright, MiniWoB++ HTML tasks (pinned).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -r requirements.txt
python -m playwright install chromium
if [ ! -d third_party/miniwob-plusplus ]; then
  mkdir -p third_party
  git clone https://github.com/Farama-Foundation/miniwob-plusplus.git third_party/miniwob-plusplus
  git -C third_party/miniwob-plusplus checkout 7fd85d71a4b60325c6585396ec4f48377d049838
fi
echo "Done. Try: python scripts/check_oracles.py"
