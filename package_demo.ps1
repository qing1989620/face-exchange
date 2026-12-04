$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$demoPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$demoPortable = Join-Path $PSScriptRoot 'output/FaceSwapDemo-Windows'
$demoAssets = Join-Path $PSScriptRoot 'assets'
$demoSite = Join-Path $PSScriptRoot '.venv/Lib/site-packages'

if (!(Test-Path -LiteralPath (Join-Path $demoAssets 'backup.mp4'))) {
    throw 'Run prepare_demo.py render before packaging.'
}

& $demoPython -m PyInstaller --noconfirm --windowed --onedir --noupx `
    --name FaceSwapDemo --collect-binaries mediapipe `
    --workpath .build/work --specpath .build --distpath .build/dist `
    --add-data "$demoAssets;assets" (Join-Path $PSScriptRoot 'app.py')
if ($LASTEXITCODE) { throw 'PyInstaller failed.' }

New-Item -ItemType Directory -Force -Path $demoPortable | Out-Null
Copy-Item -Path '.build/dist/FaceSwapDemo/*' -Destination $demoPortable -Recurse -Force
Copy-Item -LiteralPath (Join-Path $demoAssets 'backup.mp4') -Destination $demoPortable -Force
Copy-Item -LiteralPath 'README.md' -Destination (Join-Path $demoPortable '使用说明.md') -Force
Copy-Item -LiteralPath (Join-Path $demoAssets '素材与许可.txt') -Destination $demoPortable -Force

$demoLicenses = New-Item -ItemType Directory -Force -Path (Join-Path $demoPortable 'licenses')
$demoBase = (& $demoPython -c 'import sys; print(sys.base_prefix)').Trim()
Copy-Item -LiteralPath (Join-Path $demoBase 'LICENSE.txt') -Destination (Join-Path $demoLicenses.FullName 'Python.txt') -Force
Get-ChildItem -LiteralPath $demoSite -Directory -Filter '*.dist-info' | ForEach-Object {
    $demoLibrary = $_.Name -replace '\.dist-info$', ''
    $demoLicenseFiles = Get-ChildItem -LiteralPath $_.FullName -Recurse -File | Where-Object {
        $_.Name -match '^(LICEN[CS]E|COPYING|NOTICE|AUTHORS)'
    }
    foreach ($demoFile in $demoLicenseFiles) {
        Copy-Item -LiteralPath $demoFile.FullName -Destination (Join-Path $demoLicenses.FullName "$demoLibrary-$($demoFile.Name)") -Force
    }
}
& $demoPython -c "import shutil; shutil.make_archive('output/FaceSwapDemo-Windows', 'zip', 'output', 'FaceSwapDemo-Windows')"
if ($LASTEXITCODE) { throw 'Packaging ZIP failed.' }
