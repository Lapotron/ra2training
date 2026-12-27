# Rust's Windows MSVC target needs the same x64 linker and SDK as the C++ agent.
param([switch]$InstallMSVC)
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'

function Test-TrainingMsvc {
    $cl = Get-Command cl.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $link = Get-Command link.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (!$cl -or !$link -or $cl.Path -ne (Join-Path (Split-Path -Parent $link.Path) 'cl.exe')) {
        return $false  # In particular, Git's usr\bin\link.exe is a different program.
    }
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64' -and $cl.Path -notmatch '\\x64\\cl\.exe$') { return $false }
    $libs = @($env:LIB -split ';' | Where-Object { $_ })
    foreach ($file in 'kernel32.lib', 'ucrt.lib', 'vcruntime.lib') {
        if (!($libs | Where-Object { Test-Path -LiteralPath (Join-Path $_ $file) -PathType Leaf })) {
            return $false
        }
    }
    return $true
}

function Start-TrainingMsvc {
    if (Test-TrainingMsvc) { return }
    if (!(Test-Path -LiteralPath $vswhere)) { return }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { return }
    $shell = Join-Path $vs 'Common7\Tools\Launch-VsDevShell.ps1'
    if (Test-Path -LiteralPath $shell) {
        & $shell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
}

function Install-TrainingMsvc {
    $dir = Join-Path $env:TEMP ("ice-msvc-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $dir | Out-Null
    $exe = Join-Path $dir 'vs_BuildTools.exe'
    $url = 'https://aka.ms/vs/17/release/vs_BuildTools.exe'
    Write-Host 'Downloading Microsoft Visual Studio 2022 Build Tools...'
    try {
        if (Get-Command curl.exe -CommandType Application -ErrorAction SilentlyContinue) {
            curl.exe --fail --show-error --silent --location --retry 3 --output $exe $url
            if ($LASTEXITCODE) { throw 'The Microsoft Build Tools download failed.' }
        } else {
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $exe
        }
        $signature = Get-AuthenticodeSignature -LiteralPath $exe
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '(^|, )CN=Microsoft Corporation(,|$)') {
            throw 'Could not verify the Microsoft signature on vs_BuildTools.exe. Installation stopped.'
        }
        $options = '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
        if (Test-Path -LiteralPath $vswhere) {
            $existing = & $vswhere -latest -products Microsoft.VisualStudio.Product.BuildTools -version '[17.0,18.0)' -property installationPath
            if ($existing) {
                $options = 'modify --channelId VisualStudio.17.Release --installPath "' + $existing + '" ' + $options
            }
        }
        Write-Host 'Installing x64 C++ tools and the Windows SDK. Approve the Microsoft administrator prompt if requested.'
        $installer = Start-Process -FilePath $exe -ArgumentList $options -Verb RunAs -Wait -PassThru -WorkingDirectory $dir
        if ($installer.ExitCode -eq 3010) { throw 'Build Tools installed. Restart Windows and rerun setup.ps1.' }
        if ($installer.ExitCode -ne 0) {
            throw "Microsoft Build Tools installer returned $($installer.ExitCode). Check the dd_bootstrapper and dd_setup logs in %TEMP%."
        }
    } finally {
        if (Test-Path -LiteralPath $exe) { Remove-Item -LiteralPath $exe -ErrorAction SilentlyContinue }
        if (!(Get-ChildItem -LiteralPath $dir -Force | Select-Object -First 1)) {
            Remove-Item -LiteralPath $dir -ErrorAction SilentlyContinue
        }
    }
}

Start-TrainingMsvc
if (!(Test-TrainingMsvc) -and $InstallMSVC) {
    Install-TrainingMsvc
    Start-TrainingMsvc
}
if (!(Test-TrainingMsvc)) {
    throw 'The x64 Microsoft C++ compiler, linker or Windows SDK is missing. Rerun setup.ps1 with -InstallMSVC or select Desktop development with C++ in Visual Studio Installer.'
}
Write-Host "MSVC linker ready at $((Get-Command link.exe -CommandType Application | Select-Object -First 1).Path)"
