# Copyright (C) 2026 wilmtang <wilm.tang@outlook.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Install a daily indexing job (launchd on macOS, cron elsewhere)."""

import re
import subprocess
import sys
from pathlib import Path

from vault_rag.config import REPO_ROOT


# ---- Scheduled indexing -----------------------------------------------------
# `index` is incremental but manual; this installs a daily job that runs it so the
# vault stays fresh without a file watcher. The wrapper script (scripts/daily-
# index.sh) handles locking and logging; this command only installs the schedule.
SCHEDULE_LABEL = "com.vault-rag.daily-index"


def parse_hhmm(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", value.strip())
    if not match:
        raise SystemExit(f"Invalid --time {value!r}; use 24-hour HH:MM, e.g. 23:00.")
    return int(match.group(1)), int(match.group(2))


def schedule_script() -> Path:
    return REPO_ROOT / "scripts" / "daily-index.sh"


def launchd_plist(script: Path, hour: int, minute: int) -> str:
    """A launchd LaunchAgent plist that runs the daily-index script at HH:MM."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n<dict>\n'
        f"  <key>Label</key><string>{SCHEDULE_LABEL}</string>\n"
        "  <key>ProgramArguments</key>\n"
        f"  <array><string>/bin/bash</string><string>{script}</string></array>\n"
        "  <key>StartCalendarInterval</key>\n"
        f"  <dict><key>Hour</key><integer>{hour}</integer>"
        f"<key>Minute</key><integer>{minute}</integer></dict>\n"
        "</dict>\n</plist>\n"
    )


def cron_line(script: Path, hour: int, minute: int) -> str:
    return f"{minute} {hour} * * * {script}"


def run_schedule(when: str, uninstall: bool, dry_run: bool):
    """Install (or remove) a daily job that runs `rag.py index`, printing every
    file and command it creates. Uses launchd on macOS; on other platforms it
    prints a cron line to install by hand (never touching the user's crontab)."""
    script = schedule_script()
    if sys.platform != "darwin":
        hour, minute = parse_hhmm(when)
        line = cron_line(script, hour, minute)
        print(f"On this platform, add a cron entry to run the daily index at {when}:\n")
        print(f"  {line}\n")
        print("Install it with:")
        print(f"  (crontab -l 2>/dev/null; echo '{line}') | crontab -\n")
        print(f"The wrapper is self-contained: {script}")
        return

    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{SCHEDULE_LABEL}.plist"
    if uninstall:
        if dry_run:
            print("DRY RUN — would remove the scheduled daily index:")
            print(f"  launchctl unload -w {plist_path}")
            print(f"  rm {plist_path}")
            return
        subprocess.run(["launchctl", "unload", "-w", str(plist_path)], capture_output=True)
        existed = plist_path.exists()
        plist_path.unlink(missing_ok=True)
        print(f"Removed scheduled daily index ({SCHEDULE_LABEL}).")
        print(f"  {'deleted' if existed else 'no plist at'}: {plist_path}")
        return

    hour, minute = parse_hhmm(when)
    content = launchd_plist(script, hour, minute)
    if dry_run:
        print(f"DRY RUN — would schedule the daily index at {when} (macOS launchd):\n")
        print(f"Would write {plist_path}:\n\n{content}")
        print(f"Would run:\n  launchctl unload -w {plist_path}\n  launchctl load -w {plist_path}")
        return

    script.chmod(0o755)
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    plist_path.write_text(content, encoding="utf-8")
    subprocess.run(["launchctl", "unload", "-w", str(plist_path)], capture_output=True)
    loaded = subprocess.run(
        ["launchctl", "load", "-w", str(plist_path)], capture_output=True, text=True
    )
    print(f"Scheduled the daily index at {when} (macOS launchd).\n")
    print("Created / added:")
    print(f"  plist:  {plist_path}")
    print(f"  runs:   /bin/bash {script}")
    print(f"  loaded: launchctl load -w {plist_path}")
    if loaded.returncode:
        print(f"  warning: launchctl load exited {loaded.returncode}: {loaded.stderr.strip()}")
    print("\nLogs:      $XDG_STATE_HOME/vault-rag/logs (default ~/.local/state/vault-rag/logs)")
    print("Uninstall: python rag.py schedule --uninstall")
