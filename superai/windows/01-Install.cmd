@echo off
setlocal
set "ICE_INSTALL=%~dp0"
set "ICE_TARGET=%~1"
if not defined ICE_TARGET set "ICE_TARGET=%USERPROFILE%\Ice-AI"
echo Checking the Ice transfer before extraction. This takes a few minutes.
powershell.exe -NoLogo -NoProfile -NonInteractive -Command ^
 "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
 "$dest = [IO.Path]::GetFullPath($env:ICE_TARGET); if ($dest.Length -gt 85) { throw 'Use a shorter destination path.' };" ^
 "if (Test-Path -LiteralPath $dest) { throw 'Destination exists. Choose a new folder or run Check-Remote.cmd in the existing installation.' };" ^
 "$m = Get-Content -LiteralPath (Join-Path $env:ICE_INSTALL 'manifest.json') -Raw | ConvertFrom-Json;" ^
 "if ($m.format -ne 1 -or $m.files.Count -lt 5) { throw 'Incomplete transfer manifest' };" ^
 "$disk = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($dest)); $required = ($m.files | Measure-Object -Property expanded -Sum).Sum + 20GB;" ^
 "if ($disk.AvailableFreeSpace -lt $required) { throw ('Need ' + [math]::Ceiling($required / 1GB) + ' GiB free on the destination drive.') };" ^
 "foreach ($f in $m.files) { if ($f.name -notmatch '^(NVIDIA|Game-data|Engine|History-\d{4}-\d{4}|Ice)\.zip$') { throw 'Unexpected package name' };" ^
 "$path = Join-Path $env:ICE_INSTALL $f.name; Write-Host Checking $f.name;" ^
 "if ((Get-Item -LiteralPath $path).Length -ne $f.bytes -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $f.sha256) { throw ('Copy again. Damaged file ' + $f.name) } };" ^
 "foreach ($f in $m.files) { Write-Host Extracting $f.name; [IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $env:ICE_INSTALL $f.name), $dest) };" ^
 "Write-Host Installed version $m.version in $dest"
if errorlevel 1 goto failed
call "%ICE_TARGET%\Check-Remote.cmd"
if errorlevel 1 goto failed
echo Ready in "%ICE_TARGET%". Open Monitor.cmd and Train-Remote.cmd there.
if not defined ICE_UNATTENDED pause
exit /b 0
:failed
echo Installation or validation failed. See the error above.
if not defined ICE_UNATTENDED pause
exit /b 1
