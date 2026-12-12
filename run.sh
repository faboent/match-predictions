#!/bin/zsh
# Start the site at http://localhost:8000
cd "$(dirname "$0")"
.venv/bin/python -m uvicorn app:app --app-dir backend --port 8000
