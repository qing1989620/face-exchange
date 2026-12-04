param(
    [switch]$CheckOnly,
    [string]$Profile
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1')
Set-Location -LiteralPath $PSScriptRoot
$requirements = Join-Path $PSScriptRoot 'requirements.txt'
$environment = Join-Path $PSScriptRoot '.venv'
$venvPython = Join-Path $environment 'Scripts/python.exe'
$dependencyStamp = Join-Path $environment '.requirements.sha256'
$modelPath = Join-Path $PSScriptRoot 'assets/face_landmarker.task'
$modelHash = '64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF'
$modelUrl = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
$pythonProbe = 'import sys, struct, tkinter; assert sys.version_info[:2] == (3, 12) and struct.calcsize(chr(80)) == 8; print(sys.executable)'

function Find-Python312 {
    $candidates = @()
    if ($env:LOCALAPPDATA) {
        $candidates += @{ Command = (Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'); Options = @() }
    }
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) { $candidates += @{ Command = $launcher.Source; Options = @('-3.12-64') } }
    $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pathPython -and $pathPython.Source -notlike '*\WindowsApps\python.exe') {
        $candidates += @{ Command = $pathPython.Source; Options = @() }
    }
    foreach ($candidate in $candidates) {
        if (!(Test-Path -LiteralPath $candidate.Command)) { continue }
        try {
            $options = $candidate.Options
            $resolved = & $candidate.Command @options -c $pythonProbe 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path -LiteralPath $resolved)) { return $resolved }
        } catch { continue }
    }
}

function Test-Environment {
    if (Test-Path -LiteralPath $venvPython) {
        try {
            & $venvPython -c $pythonProbe 2>$null | Out-Null
            return $LASTEXITCODE -eq 0
        } catch { return $false }
    }
    return $false
}

function Test-Model {
    return ((Test-Path -LiteralPath $modelPath) -and
        ((Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash -eq $modelHash))
}

try {
    if (!(Test-Environment)) {
        $python = Find-Python312
        if (!$python) {
            if (!(Get-Command winget.exe -ErrorAction SilentlyContinue)) {
                throw 'Install 64-bit Python 3.12 with Tcl/Tk from python.org, then run Deploy.cmd again.'
            }
            Write-Host 'Installing Python 3.12 x64 for the current Windows user...'
            & winget.exe install --id Python.Python.3.12 --exact --source winget --scope user --architecture x64 --silent --accept-package-agreements --accept-source-agreements --disable-interactivity
            $python = Find-Python312
            if (!$python) { throw 'Python 3.12 x64 was not detected after setup. See the README.' }
        }
        Write-Host 'Preparing the isolated .venv environment...'
        & $python -m venv $environment
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
        if (Test-Path -LiteralPath $dependencyStamp) { Remove-Item -LiteralPath $dependencyStamp }
    }

    $dependencyHash = (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash
    $stamp = if (Test-Path -LiteralPath $dependencyStamp) { (Get-Content -LiteralPath $dependencyStamp -Raw).Trim() } else { '' }
    if ($stamp -ne $dependencyHash) {
        Write-Host 'Installing project dependencies...'
        & $venvPython -m pip install --disable-pip-version-check --requirement $requirements
        if ($LASTEXITCODE -ne 0) { throw 'Dependency download or installation failed.' }
        Set-Content -LiteralPath $dependencyStamp -Value $dependencyHash -Encoding ASCII
    }

    if (!(Test-Model)) {
        Write-Host 'Downloading the Google MediaPipe Face Landmarker model...'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $temporaryModel = "$modelPath.$([guid]::NewGuid()).download"
        try {
            for ($attempt = 1; $attempt -le 3; $attempt++) {
                try {
                    Invoke-WebRequest -Uri $modelUrl -UseBasicParsing -OutFile $temporaryModel -TimeoutSec 40
                    if ((Get-FileHash -LiteralPath $temporaryModel -Algorithm SHA256).Hash -ne $modelHash) {
                        throw 'Face Landmarker SHA-256 mismatch.'
                    }
                    Move-Item -LiteralPath $temporaryModel -Destination $modelPath -Force
                    break
                } catch {
                    if ($attempt -eq 3) { throw }
                    Start-Sleep -Seconds 2
                }
            }
        } finally {
            if (Test-Path -LiteralPath $temporaryModel) { Remove-Item -LiteralPath $temporaryModel }
        }
    }

    $runArgs = @((Join-Path $PSScriptRoot 'live.py'))
    if ($Profile) { $runArgs += @('--profile', $Profile) }
    if ($CheckOnly) { $runArgs += '--check' }
    & $venvPython @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Face Exchange exited with an error.' }
} catch {
    Write-Host ('Deployment failed: ' + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
