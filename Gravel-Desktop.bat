@echo off
setlocal
cd /d "%~dp0"
if exist "target\release\gravel-desktop.exe" (
    start "" "target\release\gravel-desktop.exe" %*
    exit /b 0
)
echo Building Gravel Desktop (release)...
cargo build --release --bin gravel-desktop
if errorlevel 1 (
    echo Build failed. Make sure Rust is installed: https://rustup.rs
    pause
    exit /b 1
)
start "" "target\release\gravel-desktop.exe" %*
