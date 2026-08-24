@echo off
REM ---------------------------------------------------------------------
REM Prepare the calibration labelling sheet.
REM
REM One-off, for Saturday 2026-08-22. Two steps that have to happen in
REM order:
REM
REM   1. Run the weekly stages by hand. They normally only run on Mondays,
REM      but the sample has to be drawn from a screened corpus that
REM      includes the post-fix articles collected since 20 August, and
REM      waiting for Monday would mean three more days of not labelling.
REM
REM   2. Draw the 176-article sample, A/B stamped. The draw refuses and
REM      exits non-zero if fewer than 176 eligible articles exist, rather
REM      than quietly producing a short sample.
REM
REM Output lands in tests\validation\calib_sheet_<stamp>.csv.
REM
REM Same full-path python as run_pipeline.cmd, for the same reason: a
REM scheduled task starts from a bare environment with no conda on PATH.
REM ---------------------------------------------------------------------

setlocal

REM See run_pipeline.cmd: print as UTF-8, so an article title outside the
REM ANSI codepage cannot abort a stage.
set "PYTHONIOENCODING=utf-8"

set "PYTHON=C:\Users\ekate\anaconda3\envs\genai_dashboard_env\python.exe"
set "PROJECT=%~dp0.."

cd /d "%PROJECT%"

if not exist "%PYTHON%" (
    echo Python not found at %PYTHON%
    exit /b 9009
)

echo ======================================================================
echo   Step 1 of 2 - refreshing the screened corpus
echo ======================================================================
"%PYTHON%" -u run_pipeline.py --group weekly
if errorlevel 1 (
    echo.
    echo   Weekly stages failed. Not drawing a sample from a corpus that
    echo   may be incomplete. Check logs\weekly_*.log
    exit /b %ERRORLEVEL%
)

echo.
echo ======================================================================
echo   Step 2 of 2 - drawing the calibration sample
echo ======================================================================
"%PYTHON%" -u tests\validation\build_calibration_sample.py

exit /b %ERRORLEVEL%
