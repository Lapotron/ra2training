@echo off
cd /d "%~dp0"
if exist "runs\ice-v2" echo Pause requested>"runs\ice-v2\STOP"
if exist "runs\campaign" echo Pause requested>"runs\campaign\STOP"
if exist "runs\ice-8m" echo Pause requested>"runs\ice-8m\STOP"
if exist "runs\ice-battle" echo Pause requested>"runs\ice-battle\STOP"
if exist "runs\ice-rapid" echo Pause requested>"runs\ice-rapid\STOP"
if exist "runs\ice-selfplay" echo Pause requested>"runs\ice-selfplay\STOP"
if exist "runs\ice-pairs" echo Pause requested>"runs\ice-pairs\STOP"
if exist "runs\ice-map" echo Pause requested>"runs\ice-map\STOP"
echo Pausing after the current batch or evaluation. Resume with Train-Pairs.cmd, Train-SelfPlay.cmd or Train-Rapid.cmd.
