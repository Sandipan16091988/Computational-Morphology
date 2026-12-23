@echo off
rem Starts the cross-architecture runs in the background (no window): the learning-rate check (60 short runs), then seed 0
rem of the 105 runs, then it stops so seed 0 can be checked. Start it again for seeds 1-4. About 40 min to the seed 0 check,
rem then about 1-2 h (estimated from timings in the cloud, not yet on this PC). 5 workers x 2 threads, as the grid.
rem Progress goes to E:\AGRNUARCHIVE\cross_architecture_log.txt; results to agrnu_cross_arch\results\. Safe to run again.
cd /d E:\AGRNUARCHIVE
start "" pythonw -u cross_architecture_runs.py
