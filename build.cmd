@echo off
rem Real Blood - build the SKSE plugin and install it into the mod folder.
setlocal enableextensions
cd /d "%~dp0"
if not exist "extern\CommonLibSSE-NG\CMakeLists.txt" (
  echo [%time%] unpacking CommonLibSSE-NG
  powershell -NoProfile -Command "Expand-Archive -Force 'CommonLibSSE-NG.zip' 'extern'" || exit /b 1
)
rem This machine's paths live in build.local.cmd next to this file (not in the repository, see .gitignore),
rem or in environment variables of the same names:
rem   set "RB_VS=<Visual Studio install folder>"
rem   set "RB_DEST=<the Real Blood mod folder>\SKSE\Plugins"
if exist "%~dp0build.local.cmd" call "%~dp0build.local.cmd"
if not defined RB_VS ( echo RB_VS is not set: create build.local.cmd with the Visual Studio install folder & exit /b 1 )
if not defined RB_DEST ( echo RB_DEST is not set: create build.local.cmd with the mod's SKSE\Plugins folder & exit /b 1 )
if not exist "%RB_VS%\VC\Auxiliary\Build\vcvars64.bat" ( echo vcvars64.bat not found under RB_VS ^(%RB_VS%^) & exit /b 1 )
call "%RB_VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )
set "VCPKG_ROOT=%RB_VS%\VC\vcpkg"
set "CM=%RB_VS%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CM%\CMake\bin;%CM%\Ninja;%PATH%"
echo [%time%] configure
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows-static-md
if errorlevel 1 exit /b 1
echo [%time%] build
cmake --build build
if errorlevel 1 exit /b 1
set "DEST=%RB_DEST%"
if not exist "%DEST%" mkdir "%DEST%"
copy /y build\RealBlood.dll "%DEST%\RealBlood.dll" || exit /b 1
copy /y build\RealBlood.pdb "%DEST%\RealBlood.pdb" >nul
echo [%time%] installed to %DEST%
exit /b 0
