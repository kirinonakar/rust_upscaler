@echo off
setlocal
cd /d "%~dp0"
if not exist "%LIBTORCH%\lib\torch_cuda.lib" (
  echo Set LIBTORCH to the CUDA LibTorch directory.
  exit /b 1
)
if not defined VCToolsInstallDir (
  for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do call "%%V\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44
)
if not defined VCToolsInstallDir exit /b 1
set "CXX=cl.exe"
set "PATH=%LIBTORCH%\lib;%PATH%"
cargo build --locked --release --features kandinsky || exit /b 1
if not exist target\Kandinsky-5090\models mkdir target\Kandinsky-5090\models
for %%F in (kandinsky.exe rust_upscaler.exe DirectML.dll) do copy /y "target\release\%%F" target\Kandinsky-5090\ >nul || exit /b 1
for %%F in ("%LIBTORCH%\lib\*.dll") do if /i not "%%~nxF"=="torch_python.dll" if /i not "%%~nxF"=="shm.dll" copy /y "%%F" target\Kandinsky-5090\ >nul || exit /b 1
echo Built target\Kandinsky-5090
