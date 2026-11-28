@echo off
REM Build C++ acceleration module rag_engine_cpp.pyd
REM Requires MinGW g++ and pybind11 (pip install pybind11)
set ROOT=%~dp0..
set INC1=C:\Users\%USERNAME%\AppData\Local\Python\pythoncore-3.13-64\Include
REM fallback to current python include
for /f "delims=" %%i in ('python -c "import sysconfig; print(sysconfig.get_paths()['include'])"') do set INC1=%%i
for /f "delims=" %%i in ('python -c "import pybind11; print(pybind11.get_include())"') do set INC2=%%i
set PYLIB=
for /f "delims=" %%i in ('python -c "import sysconfig, pathlib; print(pathlib.Path(sysconfig.get_config_var('LIBDIR')) / sysconfig.get_config_var('LDLIBRARY'))"') do set PYLIB=%%i
if not exist "%PYLIB%" set PYLIB=C:\Users\%USERNAME%\AppData\Local\Python\pythoncore-3.13-64\libs\python313.lib
echo INC1=%INC1%
echo INC2=%INC2%
echo PYLIB=%PYLIB%
g++ -O3 -Wall -shared -std=c++17 -DMS_WINDOWS -DWIN32 -I"%INC1%" -I"%INC2%" "%~dp0rag_engine_cpp.cpp" -o "%ROOT%\rag_engine_cpp.cp313-win_amd64.pyd" "%PYLIB%" -static-libgcc -static-libstdc++ 2>&1
if exist "%ROOT%\rag_engine_cpp.cp313-win_amd64.pyd" (
  echo BUILD OK
  REM copy pthread if needed
  copy /Y "C:\Users\%USERNAME%\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin\libwinpthread-1.dll" "%ROOT%\" 2>nul
) else echo BUILD FAILED
pause
