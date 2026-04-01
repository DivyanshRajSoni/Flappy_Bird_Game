@echo off
echo Cleaning unused files...

REM Delete unused Python file
if exist agent_new.py (
    del agent_new.py
    echo ✓ Deleted agent_new.py
)

REM Delete Python cache
if exist __pycache__ (
    rmdir /s /q __pycache__
    echo ✓ Deleted __pycache__
)

REM Delete .sixth if exists
if exist .sixth (
    del .sixth
    echo ✓ Deleted .sixth
)

echo.
echo Cleanup complete! Repository is ready for GitHub.
echo.
echo Note: Model files (*.pth) are kept but will be ignored by git.
pause
