$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
    npm.cmd ci --ignore-scripts --no-audit --no-fund
    if($LASTEXITCODE -ne 0){throw "Could not install monitor libraries"}
    New-Item -ItemType Directory -Force vendor | Out-Null
    Copy-Item -LiteralPath node_modules/bootstrap/dist/css/bootstrap.min.css,node_modules/bootstrap/dist/js/bootstrap.bundle.min.js,node_modules/chart.js/dist/chart.umd.min.js -Destination vendor/
    Copy-Item -LiteralPath node_modules/bootstrap/LICENSE -Destination vendor/bootstrap-LICENSE
    Copy-Item -LiteralPath node_modules/chart.js/LICENSE.md -Destination vendor/chartjs-LICENSE.md
} finally {Pop-Location}
