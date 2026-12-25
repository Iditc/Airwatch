@echo off
:: AirWatch — daily data refresh
:: Fetches live air quality data (WAQI) and fire hotspots (NASA FIRMS)
:: Scheduled to run daily via Windows Task Scheduler

cd /d "C:\Users\cohen\PycharmProjects\airwatch"
call .venv\Scripts\activate.bat

set FAILED=0

echo [%date% %time%] === Refresh started === >> data\refresh_log.txt

echo [%date% %time%] Running refresh_waqi_data.py ... >> data\refresh_log.txt
python scripts\refresh_waqi_data.py >> data\refresh_log.txt 2>&1
echo [%date% %time%] WAQI refresh exit code: %errorlevel% >> data\refresh_log.txt
if %errorlevel% neq 0 set FAILED=1

echo [%date% %time%] Running refresh_firms_data.py ... >> data\refresh_log.txt
python scripts\refresh_firms_data.py >> data\refresh_log.txt 2>&1
echo [%date% %time%] FIRMS refresh exit code: %errorlevel% >> data\refresh_log.txt
if %errorlevel% neq 0 set FAILED=1

echo [%date% %time%] === Refresh finished === >> data\refresh_log.txt
exit /b %FAILED%
