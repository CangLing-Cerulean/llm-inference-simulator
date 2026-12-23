[CmdletBinding()]
param([switch]$Test)

$ErrorActionPreference = 'Stop'
$compiler = (Get-Command g++ -CommandType Application).Source
$output = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Path $output -Force | Out-Null
$flags = @('-std=c++17', '-O2', '-Wall', '-Wextra', '-Wconversion', '-pedantic',
    '-I', 'include', 'src/engine.cpp', 'src/scheduler.cpp', 'src/qubo.cpp', 'src/offline_qubo.cpp', 'src/calibrated.cpp')
if ($IsWindows) {
    $flags += '-static'
}
$extension = if ($IsWindows) { '.exe' } else { '' }
$systemLibraries = @()
if ($IsWindows) { $systemLibraries += '-lshell32' }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $compiler @flags 'src/main.cpp' @systemLibraries '-o' "build/llm_sim$extension"
    if ($LASTEXITCODE -ne 0) { throw "g++ exited with code $LASTEXITCODE" }
    Write-Output (Join-Path $output "llm_sim$extension")
    if ($Test) {
        & $compiler @flags 'tests/engine_tests.cpp' '-o' "build/engine_tests$extension"
        if ($LASTEXITCODE -ne 0) { throw "g++ exited with code $LASTEXITCODE" }
        & (Join-Path $output "engine_tests$extension")
        if ($LASTEXITCODE -ne 0) { throw "Tests exited with code $LASTEXITCODE" }
    }
} finally {
    Pop-Location
}
