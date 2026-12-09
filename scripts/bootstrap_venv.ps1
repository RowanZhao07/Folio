$ErrorActionPreference = 'Stop'
$bootstrap = Join-Path $PSScriptRoot 'bootstrap_venv.py'
foreach ($name in @('py', 'python')) {
    $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $command) { continue }
    $options = @()
    if ($name -eq 'py') { $options += '-3' }
    & $command.Source @options -c 'import sys; sys.exit(sys.version_info < (3, 10))'
    if ($LASTEXITCODE -ne 0) { continue }
    & $command.Source @options -X utf8 $bootstrap
    exit $LASTEXITCODE
}
Write-Host 'Install Python 3.10 or later, then run Start-Folio.cmd again.'
exit 1
