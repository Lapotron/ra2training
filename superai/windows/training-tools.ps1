# Resolve tools for this PowerShell process and its child builds, including
# when the calling CMD window predates an installation or PATH change.
param([switch]$InstallTools)
$ErrorActionPreference = 'Stop'
$tools = Join-Path (Split-Path -Parent $PSScriptRoot) 'runtime\tools'
$cargo = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$cargoBin = Join-Path $cargo 'bin'
$uvBin = Join-Path $tools 'uv-0.13.8'
$links = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links'

function Find-TrainingTool([string]$Name, [string[]]$Folders) {
    $app = Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($app) { return $app.Source }
    foreach ($folder in $Folders) {
        if (!$folder) { continue }
        $candidate = Join-Path $folder $Name
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $env:Path = "$folder;$env:Path"
            return $candidate
        }
    }
}

function Get-TrainingDownload([string]$Uri, [string]$Name, [string]$Sha256) {
    New-Item -ItemType Directory -Path $tools -Force | Out-Null
    $file = Join-Path $tools $Name
    if (!(Test-Path -LiteralPath $file -PathType Leaf) -or
            (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Sha256) {
        Write-Host "Downloading $Uri"
        if (Get-Command curl.exe -CommandType Application -ErrorAction SilentlyContinue) {
            curl.exe --fail --show-error --silent --location --retry 3 --output $file $Uri
            if ($LASTEXITCODE) { throw "Download failed for $Name" }
        } else {
            Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $file
        }
    }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Sha256) {
        throw "SHA-256 mismatch for $Name"
    }
    return $file
}

$rustup = Find-TrainingTool 'rustup.exe' @($cargoBin, "$env:USERPROFILE\.cargo\bin", $links)
if (!$rustup) {
    if (!$InstallTools) { throw "Rustup is missing. Rerun setup.ps1 with -InstallTools or install Rustup in $cargoBin." }
    $installer = Get-TrainingDownload 'https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-pc-windows-msvc/rustup-init.exe' 'rustup-init.exe' '0dc87b5146cae6cc2f7dd73ba0c44d5937cdbb50b3937d6a5bb3b9a8f303876b'
    & $installer -y --no-modify-path --profile minimal --default-toolchain none
    if ($LASTEXITCODE) { throw "Rustup installation failed with code $LASTEXITCODE" }
    $rustup = Find-TrainingTool 'rustup.exe' @($cargoBin)
    if (!$rustup) { throw "Rustup installation did not produce $cargoBin\rustup.exe" }
}
Write-Host "Rustup found at $rustup"
if (!(Find-TrainingTool 'cargo.exe' @((Split-Path -Parent $rustup), $cargoBin))) {
    throw "Rustup is present but cargo.exe is missing. Repair the Rustup installation at $rustup."
}

$uv = Find-TrainingTool 'uv.exe' @($env:UV_INSTALL_DIR, "$env:USERPROFILE\.local\bin", $links, $uvBin)
if (!$uv) {
    if (!$InstallTools) { throw 'uv is missing. Rerun setup.ps1 with -InstallTools or install uv.' }
    $zip = Get-TrainingDownload 'https://github.com/astral-sh/uv/releases/download/0.13.8/uv-x86_64-pc-windows-msvc.zip' 'uv-0.13.8.zip' '529e78a9cec6cd7e3e014f7ecd8bda0c113969d4ed0f2efeedb85c30943325b8'
    Expand-Archive -LiteralPath $zip -DestinationPath $uvBin -Force
    $uv = Find-TrainingTool 'uv.exe' @($uvBin)
    if (!$uv) { throw "Missing uv.exe after extracting $zip" }
}
Write-Host "uv found at $uv"
