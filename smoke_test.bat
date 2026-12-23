@echo off
rem A few-minute end-to-end check on fake data, in E:\AGRNUARCHIVE\agrnu_morph_smoke (the real folder is not touched).
cd /d E:\AGRNUARCHIVE
python -u run_grid.py --smoke
echo.
echo Smoke test finished: see smoke_log.txt
pause
