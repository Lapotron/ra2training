param([string]$GameDir=$env:RA2_DIR,[switch]$DataOnly,[switch]$Ice,[switch]$Headless,[switch]$InstallTools,[switch]$InstallMSVC)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if (!$GameDir) { throw 'Pass -GameDir or set RA2_DIR to your YR installation.' }
$yr="$PSScriptRoot\runtime\yr"
New-Item -Force -ItemType Directory $yr | Out-Null
# Keep loose overrides, game DLLs and mod archives out of the training environment.
$files='ra2.mix','ra2md.mix','gamemd.exe','language.mix','langmd.mix','multi.mix','multimd.mix','maps01.mix','maps02.mix','mapsmd03.mix','expandmd01.mix'
foreach($item in (Get-ChildItem -LiteralPath $yr -Force)) {
    if ($item.Name -notin $files) {throw "Unexpected override $($item.Name) in $yr"}
}
foreach($name in $files) {
    $src=Join-Path $GameDir $name
    $dst=Join-Path $yr $name
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) {
        if ($name -in 'ra2.mix','ra2md.mix','gamemd.exe','language.mix','langmd.mix') {throw "Missing $src"}
        continue
    }
    if (!(Test-Path -LiteralPath $dst)) {Copy-Item -LiteralPath $src -Destination $dst}
    if ((Get-FileHash -LiteralPath $dst).Hash -ne (Get-FileHash -LiteralPath $src).Hash) {throw "Local archive mismatch for $name"}
}
Get-ChildItem $yr -File | Get-FileHash | Select-Object @{n='File';e={Split-Path $_.Path -Leaf}},Hash | ConvertTo-Json | Set-Content runtime/archives.json -Encoding ASCII
if ($DataOnly) {return}
& "$PSScriptRoot\windows\msvc.ps1" -InstallMSVC:$InstallMSVC
& "$PSScriptRoot\windows\training-tools.ps1" -InstallTools:$InstallTools
if (!(Test-Path runtime/dotnet/dotnet.exe)) {
    Invoke-WebRequest -UseBasicParsing https://dot.net/v1/dotnet-install.ps1 -OutFile runtime/dotnet-install.ps1
    & ./runtime/dotnet-install.ps1 -Version 8.0.428 -InstallDir "$PSScriptRoot\runtime\dotnet" -NoPath
}
rustup.exe toolchain install 1.98.0 --profile minimal --no-self-update
if ($LASTEXITCODE) {throw 'Rustup was found, but installing Rust 1.98.0 failed. See the download or installation error above.'}
$env:UV_HTTP_TIMEOUT=600
if (!(Test-Path .venv/Scripts/python.exe)) {
    uv.exe venv --python 3.12 .venv
    if ($LASTEXITCODE) {throw 'Could not create the Python 3.12 environment'}
}
uv.exe pip install --python .venv/Scripts/python.exe -r requirements.txt --torch-backend cu128
if ($LASTEXITCODE) {throw 'Python environment setup failed'}
& ./build.ps1 -Stack -Viewer:(!$Headless) -Agent
if ($Ice) {
    & "$PSScriptRoot\build-campaign-io.ps1" -GruWidth 1536 | Tee-Object -Variable build
    $actor = Get-Item -LiteralPath ($build | Select-Object -Last 1)
    if ($actor.Name -ne 'frontier-io.exe' -or !(Test-Path -LiteralPath (Join-Path $actor.DirectoryName 'field.json'))) {
        throw 'Missing wide Ice actor or its build manifest'
    }
    Set-Content -LiteralPath "$PSScriptRoot\runtime\ice-actor.txt" -Value $actor.FullName -Encoding utf8
    Write-Output "Ice actor ready at $($actor.FullName)"
}
