[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Gpu = 'Vulkan1',
    [int]$Port = 18081,
    [switch]$Concurrent
)

$ErrorActionPreference = 'Stop'
$serverPath = (Resolve-Path -LiteralPath $Server).Path
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
try {
    $listener.ExclusiveAddressUse = $true
    $listener.Start()
} finally {
    $listener.Stop()
}

$slots = if ($Concurrent) { 4 } else { 1 }
$context = 2048 * $slots
$serverArgs = @(
    '-m', ('"{0}"' -f $modelPath), '--device', $Gpu, '-ngl', '99',
    '--host', '127.0.0.1', '--port', $Port, '-c', $context, '-np', $slots,
    '--no-cache-prompt', '--cache-ram', '0', '-lv', '4'
)
$processOptions = @{
    FilePath = $serverPath
    ArgumentList = $serverArgs
    PassThru = $true
    WindowStyle = 'Hidden'
    RedirectStandardOutput = Join-Path $output 'server.stdout.log'
    RedirectStandardError = Join-Path $output 'server.stderr.log'
}
$serverProcess = Start-Process @processOptions
try {
    $deadline = [datetime]::UtcNow.AddSeconds(45)
    $ready = $false
    do {
        if ($serverProcess.HasExited) {
            throw "llama-server exited with code $($serverProcess.ExitCode). Check server.stderr.log."
        }
        $healthArgs = @('--noproxy', '*', '--silent', '--output', 'NUL', '--write-out',
            '%{http_code}', '--connect-timeout', '1', '--max-time', '2', "http://127.0.0.1:$Port/health")
        $health = & curl.exe @healthArgs
        $ready = $LASTEXITCODE -eq 0 -and $health -eq '200'
        if (-not $ready) { Start-Sleep -Milliseconds 300 }
    } until ($ready -or [datetime]::UtcNow -ge $deadline)
    if (-not $ready) { throw 'llama-server did not become ready' }
    $probe = Join-Path $PSScriptRoot 'local_model_probe.py'
    $samples = Join-Path $output 'samples.json'
    $probeArgs = @('--port', $Port, '--out', $samples)
    if ($Concurrent) { $probeArgs += '--concurrent' }
    & python -B $probe @probeArgs
    if ($LASTEXITCODE -ne 0) { throw "Probe exited with code $LASTEXITCODE" }
    Get-Item -LiteralPath $samples
} finally {
    if (-not $serverProcess.HasExited) { $serverProcess.Kill() }
    $serverProcess.WaitForExit()
    $serverProcess.Dispose()
}
