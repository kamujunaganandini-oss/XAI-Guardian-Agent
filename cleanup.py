#!/usr/bin/env python3
"""
Standalone cleanup script — purge expired sessions (>24h).
Run via cron:  0 * * * * /usr/bin/python3 /app/cleanup.py
Or call POST /api/cleanup from an uptime monitor.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from agents import session_store as ss

purged = ss.purge_expired()
print(f"Purged {purged} expired session(s).")
