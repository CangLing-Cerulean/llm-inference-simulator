[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Headers,
    [Parameter(Mandatory)][string]$Model,
    [string]$OutputDirectory = 'results/native',
    [string]$Gpu = 'Vulkan1',
    [ValidateSet('all','bench','live','probe','fusion')][string]$Mode = 'all'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtimePath = (Resolve-Path -LiteralPath $Runtime).Path
$headerPath = (Resolve-Path -LiteralPath $Headers).Path
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$runDir = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$native = Join-Path $runDir 'llama_native.exe'
$compiler = (Get-Command g++ -CommandType Application).Source
$versionText = (& (Join-Path $runtimePath 'llama-server.exe') --version 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0 -or $versionText -notmatch 'ac4cdde') {
    throw 'Use llama.cpp runtime and headers from ac4cdde for this benchmark'
}
$sources = @('experiments/llama_native.cpp','src/engine.cpp','src/scheduler.cpp','src/qubo.cpp','src/calibrated.cpp') |
    ForEach-Object { Join-Path $root $_ }
& $compiler -std=c++17 -O2 -Wall -Wextra -I (Join-Path $root 'include') -I $headerPath @sources `
    -L $runtimePath '-l:llama.dll' '-l:ggml.dll' '-l:ggml-base.dll' -o $native
if ($LASTEXITCODE -ne 0) { throw 'Native backend build failed' }
$priorPath = $env:PATH
$priorBackend = $env:GGML_BACKEND_PATH
$env:PATH = "$runtimePath;$priorPath"
$env:GGML_BACKEND_PATH = Join-Path $runtimePath 'ggml-vulkan.dll'
try {
    @{
        model = [IO.Path]::GetFileName($modelPath)
        model_sha256 = (Get-FileHash -LiteralPath $modelPath).Hash
        llama_sha256 = (Get-FileHash -LiteralPath (Join-Path $runtimePath 'llama.dll')).Hash
        llama_cpp_commit = 'ac4cdde'
        gpu = $Gpu
        environment = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)
        n_ctx = 8192
        n_batch = 4096
        n_ubatch = 512
        threads = 4
        slots = 4
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runDir 'metadata.json') -Encoding utf8
    foreach ($case in @('live','bench','probe','fusion')) {
        if ($Mode -ne 'all' -and $Mode -ne $case) { continue }
        $process = Start-Process -FilePath $native -ArgumentList @($case, ('"{0}"' -f $modelPath), $Gpu, ('"{0}"' -f (Join-Path $runDir "$case.csv"))) `
            -WindowStyle Hidden -PassThru -Wait -WorkingDirectory $runtimePath `
            -RedirectStandardError (Join-Path $runDir "$case.stderr.log") -RedirectStandardOutput (Join-Path $runDir "$case.stdout.log")
        if ($process.ExitCode -ne 0) { throw "Native $case failed with exit code $($process.ExitCode). See $runDir" }
    }
} finally {
    $env:PATH = $priorPath
    $env:GGML_BACKEND_PATH = $priorBackend
}
