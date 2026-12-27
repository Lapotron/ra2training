# Stage the published initializer without touching an existing league.
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root 'runs\hf-v0036'
$base = 'https://huggingface.co/azuss2/ra2-ice-8m/resolve/c4f34ecc34fb803b9e55205aa64640f78f3c85a6'
$files = @{
    'ice-8m.pt' = '99da084ad4a84bec7df69a1503bdc88921092ceca65a3dba5a33e7a3ac30df90'
    'ice-8m.book' = 'fa79e67b68167e925c538012558325c31fc3af7bdba295d0932fb62ceec2009c'
}
New-Item -ItemType Directory -Path $dest -Force | Out-Null
foreach ($name in $files.Keys) {
    $target = Join-Path $dest $name
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $files[$name]) {
            throw "Unexpected contents in $target. Move the file aside before retrying."
        }
        continue
    }
    $local = Join-Path $root $name
    if ((Test-Path -LiteralPath $local -PathType Leaf) -and
        (Get-FileHash -LiteralPath $local -Algorithm SHA256).Hash -eq $files[$name]) {
        Copy-Item -LiteralPath $local -Destination $target
        continue
    }
    Write-Host "Downloading v0036 $name"
    $tmp = Join-Path $dest ([guid]::NewGuid().ToString('N') + '.part')
    try {
        curl.exe --fail --location --retry 5 --output $tmp "$base/$name"
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $files[$name]) {
            throw "Failed to download and verify $name"
        }
        [IO.File]::Move($tmp, $target)
    } finally {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp }
    }
}
Write-Host 'Ice 8M v0036 checkpoint and opening book verified.'
