param([Parameter(Position=0)][string]$Label = 'iter-1')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if ($Label -notmatch '^iter-[0-9]+$') { throw 'Use a label like iter-1.' }
python tools/daytona_run_full_once.py --candidate solution/submission.py --aa-control
