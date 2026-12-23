@echo off
rem Starts the learning-rate confound runs in the background (no window): text and physics at learning rate 0.003 in
rem SeqNet, the transformer and the 1D CNN, both losses, 5 seeds (60 runs), copied from the 0.01 runs with only the
rem learning rate changed. About 2.5 h (estimated from the earlier runs). 5 workers x 2 threads, as the grid.
rem Progress goes to E:\AGRNUARCHIVE\confound_bulletproofing_log.txt; results to agrnu_lr_confound\results\. Safe to run again.
cd /d E:\AGRNUARCHIVE
start "" pythonw -u confound_bulletproofing.py
