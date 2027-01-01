param([string]$IndexUrl, [switch]$Offline, [string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $OutputDirectory) { $OutputDirectory = Join-Path 'dist' (-join [char[]](0x65B0,0x7248)) }
    $python = Join-Path $PSScriptRoot '.buildenv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        py.exe -3.10 -m venv .buildenv
        if ($LASTEXITCODE -ne 0) { throw 'Need Python 3.10 x64 with venv' }
    }
    function Invoke-DiceBuildPython {
        & $python @args
        if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)." }
    }
    $options = @('--disable-pip-version-check', '--only-binary=:all:')
    if ($IndexUrl) { $options += @('--index-url', $IndexUrl) }
    if (-not $Offline) {
        Invoke-DiceBuildPython -m pip install @options -r requirements.txt 'PyInstaller==6.16.0'
    }
    Invoke-DiceBuildPython -m pip check
    Invoke-DiceBuildPython -X utf8 -m unittest discover -s tests
    Invoke-DiceBuildPython -c "import main, mss.windows"
    $pack = @('--noconfirm', '--log-level', 'WARN', '--onefile', '--noupx',
        '--workpath', '.build\work', '--specpath', '.build', '--distpath', $OutputDirectory,
        '--add-data', "$PSScriptRoot\assets;assets",
        '--add-data', "$PSScriptRoot\catalog_items.json;.",
        '--add-data', "$PSScriptRoot\catalog_effects.json;.")
    # Only active gameplay requests elevation at runtime. Offline modes never need it.
    Invoke-DiceBuildPython -m PyInstaller @pack --name WWDice --console main.py
    Invoke-DiceBuildPython -m PyInstaller @pack --name WWLoadouts --windowed studio.py
    Copy-Item -LiteralPath 'manual.cmd' -Destination $OutputDirectory
    Copy-Item -LiteralPath 'usage.txt' -Destination (Join-Path $OutputDirectory (-join [char[]](0x4F7F,0x7528,0x8BF4,0x660E,0x2E,0x74,0x78,0x74)))
    Get-Item -LiteralPath (Join-Path $OutputDirectory 'WWDice.exe'), (Join-Path $OutputDirectory 'WWLoadouts.exe')
} finally {
    Pop-Location
}
