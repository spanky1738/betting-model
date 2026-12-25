#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
pip install -q --break-system-packages -r requirements.txt 2>/dev/null || pip install -q -r requirements.txt
python3 refresh.py
python3 dfs_refresh.py
ls -la out
