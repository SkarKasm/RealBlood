@echo off
rem Leave this window open. Claude drops build.request in this folder; the watcher builds and
rem writes build.log and build.done (ok / failed). Close the window to stop.
setlocal enableextensions
cd /d "%~dp0"
title Real Blood build watcher
echo Watching %cd% for build.request ...
:loop
if exist build.request (
  del build.request
  echo [%date% %time%] build requested
  call build.cmd > build.log 2>&1
  if errorlevel 1 ( echo failed> build.done ) else ( echo ok> build.done )
  type build.done
)
timeout /t 3 /nobreak >nul
goto loop
