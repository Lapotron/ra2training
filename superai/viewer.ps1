# RA Arena's broad PNG ignore rule omitted six include_bytes! inputs.
# Supply the matching local VERA20K icons only for the duration of the build.
param([switch]$WithIni)
$ErrorActionPreference='Stop'
$arena=(Resolve-Path "$PSScriptRoot\..\ra-arena").Path
$folder="third_party\vera20k\src\render\room_icons"
$env:CARGO_TARGET_DIR="$arena\target"
$added=@()
Push-Location $arena
try {
    New-Item -ItemType Directory -Force $folder | Out-Null
    foreach($file in @('hourglass-amber-anim-16.png') + (0..4 | ForEach-Object {"ping-$_-16.png"})) {
        $dest=Join-Path $folder $file
        if (!(Test-Path -LiteralPath $dest)) {
            $src="$PSScriptRoot\..\vera20k\src\render\room_icons\$file"
            [IO.File]::Copy($src,"$arena\$dest",$false)
            $added+=@{path=$dest;hash=(Get-FileHash -LiteralPath $src).Hash}
        }
    }
    # Keep the original viewer for deterministic captures and the director.
    if (!(Test-Path -LiteralPath "$arena\target\fast\ra-arena-viewer.exe")) {
        cargo +1.98.0 build --manifest-path third_party/vera20k/Cargo.toml --locked --profile fast -p vera20k --features arena --bin ra-arena-viewer
        if ($LASTEXITCODE) {throw 'Viewer compilation failed'}
    }
    $options=@()
    if ($WithIni) { $options+=@('--ini') }
    & "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\viewer\overlay.py" @options
    if ($LASTEXITCODE) {throw 'Interactive viewer compilation failed'}
} finally {
    foreach($item in $added) {
        if ((Get-FileHash -LiteralPath $item.path).Hash -eq $item.hash) {
            Remove-Item -LiteralPath $item.path
        }
    }
    Pop-Location
}
