#!/bin/zsh
# Double-click this file in Finder to start the VocalPilot website and open it in the browser.
# Stop it by closing this Terminal window (or pressing Ctrl+C in it).
cd "$(dirname "$0")"                                  # the project folder (where this file lives)
(sleep 3 && open "http://localhost:8000") &           # open the browser once the server is up
uv run python -m vocalpilot.web.server                # start the website (runs offline, this computer only)
