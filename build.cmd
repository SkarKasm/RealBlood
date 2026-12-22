@echo off
rem Real Blood - build the SKSE plugin and install it into the MO2 mod folder.
setlocal enableextensions
cd /d "%~dp0"
if not exist "extern\CommonLibSSE-NG\CMakeLists.txt" (
  echo [%time%] unpacking CommonLibSSE-NG
  powershell -NoProfile -Command "Expand-Archive -Force 'CommonLibSSE-NG.zip' 'extern'" || exit /b 1
)
call "<Visual Studio folder>\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo vcvars64 failed & exit /b 1 )
set "VCPKG_ROOT=<Visual Studio folder>\VC\vcpkg"
set "CM=<Visual Studio folder>\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CM%\CMake\bin;%CM%\Ninja;%PATH%"
echo [%time%] configure
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows-static-md
if errorlevel 1 exit /b 1
echo [%time%] build
cmake --build build
if errorlevel 1 exit /b 1
set "DEST=<mod folder>\SKSE\Plugins"
if not exist "%DEST%" mkdir "%DEST%"
copy /y build\RealBlood.dll "%DEST%\RealBlood.dll" || exit /b 1
copy /y build\RealBlood.pdb "%DEST%\RealBlood.pdb" >nul
echo [%time%] installed to %DEST%
exit /b 0
