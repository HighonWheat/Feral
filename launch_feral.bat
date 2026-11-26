@echo off
title Feral Studio — Local Autonomous AI (Qwen3.5-9B GRPO DoRA)
cd /d "%~dp0"
echo Launching Feral Studio on RTX 5070 Ti...
echo Your browser will open at http://127.0.0.1:8765 once weights finish loading (~12 seconds).
echo.
python server_command_center.py --serve --host 127.0.0.1 --port 8765 --open
pause
