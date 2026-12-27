@echo off
setlocal
cd /d "%~dp0"
echo Choose Yuri's Revenge, Skirmish, Battle. Play Iraq against one Brutal computer.
echo Try Heck Freezes Over first. Switch starting positions and opponents between games.
echo Finish the battle, then exit VERA normally. Wins and losses both help.
echo Keep this window open. Each session saves separately under runs\human.
".venv\Scripts\python.exe" record_human.py --record
pause
