# Build Gravel Engine on Windows (PowerShell)
$ErrorActionPreference = "Stop"
Write-Host "Building Gravel Engine (release)..." -ForegroundColor Green
cargo build --release --workspace
Write-Host "`nBinary ready at: target\release\gravel.exe" -ForegroundColor Cyan
Write-Host "Try: .\target\release\gravel.exe doctor"
Write-Host "Try: .\target\release\gravel.exe bench"
Write-Host "Try: .\target\release\gravel.exe plan all"
