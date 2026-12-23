@echo off
rem Waits for the learning-rate check to finish, stops the running grid after its current run and restarts it
rem with the 10-CPU settings. No window; what it does goes to E:\AGRNUARCHIVE\restart_log.txt.
cd /d E:\AGRNUARCHIVE
start "" pythonw -u restart_after_lr.py
