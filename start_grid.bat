@echo off
rem Starts the grid in the background (no window); progress goes to E:\AGRNUARCHIVE\grid_log.txt. Safe to run again: finished runs are skipped.
cd /d E:\AGRNUARCHIVE
start "" pythonw -u run_grid.py
