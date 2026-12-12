#!/bin/zsh
# Download the latest data and rebuild football + basketball predictions (run daily, or press Refresh on the site)
cd "$(dirname "$0")/backend"
../.venv/bin/python predict.py && ../.venv/bin/python nba.py > /dev/null && echo "basketball updated"
