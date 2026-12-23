@echo off
rem Starts the GELU fourwave learning-rate follow-up in the background (no window): 10 runs, 5 workers x 2 threads, about half an hour.
rem Progress goes to E:\AGRNUARCHIVE\gelu_fourwave_ambiguous_log.txt; the verdict to agrnu_followup_gelu_fourwave\results\. Safe to run again.
cd /d E:\AGRNUARCHIVE
start "" pythonw -u gelu_fourwave_ambiguous.py
