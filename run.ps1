param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('build', 'search', 'mcp', 'serve', 'evaluate', 'evaluate-live', 'mcp-smoke')]
    [string] $Action,
    [string] $Question,
    [ValidateSet('vector', 'hybrid', 'rerank', 'weighted')]
    [string] $Mode = 'hybrid',
    [switch] $SkipRerank
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $repoPython = Join-Path $PSScriptRoot '..\..\venv\Scripts\python.exe'
    $cachedRuntime = Join-Path $PSScriptRoot '.cache\runtime'
    $arguments = @($Action)
    if ($Action -in @('search', 'mcp-smoke')) {
        if ([string]::IsNullOrWhiteSpace($Question)) { throw 'Supply -Question.' }
        $arguments += $Question
    }
    if ($Action -eq 'search') { $arguments += @('--mode', $Mode) }
    if ($SkipRerank -and $Action -eq 'evaluate') { $arguments += '--skip-rerank' }
    if (Test-Path -LiteralPath $projectPython -PathType Leaf) {
        & $projectPython -X utf8 main.py @arguments
    } elseif ((Test-Path -LiteralPath $repoPython -PathType Leaf) -and
              (Test-Path -LiteralPath $cachedRuntime -PathType Container)) {
        # A Windows --target install needs site.addsitedir to execute .pth files.
        @'
import runpy
import site
import sys

sys.path.insert(0, ".cache/runtime")
site.addsitedir(".cache/runtime")
runpy.run_path("main.py", run_name="__main__")
'@ | & $repoPython -X utf8 - @arguments
    } else {
        throw 'Create the C12 Python environment first. See README.md.'
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
