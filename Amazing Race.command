#!/bin/bash
# Double-click: starts the race program and opens its window.
cd "$(dirname "$0")" || exit 1
osascript -e 'tell application "Terminal" to set miniaturized of front window to true' >/dev/null 2>&1
if python3 run.py car; then
    # everything went well: close this Terminal window too
    osascript -e 'tell application "Terminal" to close (every window whose name contains "Amazing Race.command") saving no' >/dev/null 2>&1 &
    exit 0
fi
osascript -e 'tell application "Terminal" to set miniaturized of front window to false' >/dev/null 2>&1
echo
echo "The program stopped with a problem (see above). Press ENTER to close."
read -r
