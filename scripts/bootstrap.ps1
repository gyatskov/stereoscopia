$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Find-Uv {
    $Command = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
    if ($Command) {
        return $Command.Source
    }
    $InstallDirectory = Join-Path $env:USERPROFILE '.local\bin'
    if ($env:UV_INSTALL_DIR) {
        $InstallDirectory = $env:UV_INSTALL_DIR
    }
    foreach ($Candidate in @(
        (Join-Path $InstallDirectory 'uv.exe'),
        (Join-Path $env:USERPROFILE '.cargo\bin\uv.exe')
    )) {
        if (Test-Path -LiteralPath $Candidate -PathType Leaf) {
            return $Candidate
        }
    }
    return $null
}

function Invoke-Uv {
    & $script:Uv @args
    if ($LASTEXITCODE -ne 0) {
        throw "uv failed with exit code $LASTEXITCODE."
    }
}

Push-Location -LiteralPath $ProjectRoot
try {
    if (-not (Get-Command git -CommandType Application -ErrorAction SilentlyContinue)) {
        throw 'Git is required for the S2M2 and AnyCalib dependencies. Install Git and rerun.'
    }

    $script:Uv = Find-Uv
    if (-not $script:Uv) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $script:Uv = Find-Uv
        if (-not $script:Uv) {
            throw 'uv installation failed: uv.exe was not found.'
        }
    }

    Invoke-Uv python install 3.11
    if (-not (Test-Path -LiteralPath '.venv' -PathType Container)) {
        Invoke-Uv venv --python 3.11 .venv
    }
    $Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    Invoke-Uv pip install --python $Python --editable "${ProjectRoot}[all,anycalib]"

    Write-Host "`nBootstrap complete. From the project directory, run:"
    Write-Host '  .\.venv\Scripts\python.exe -m stereoscopia --backend opencv_cpu'
    Write-Host '  .\.venv\Scripts\python.exe -m stereoscopia calibrate checkerboard --columns 9 --rows 6 --square-size 0.025'
    Write-Host '  .\.venv\Scripts\python.exe -m stereoscopia calibrate anycalib --columns 9 --rows 6 --square-size 0.025'
}
finally {
    Pop-Location
}
