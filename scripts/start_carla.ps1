param([string]$Config = '', [int]$StartupTimeout = 180)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Config) { $Config = Join-Path $projectRoot 'configs\simulation_baseline.json' }
$settings = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
$carlaRoot = $settings.carla_root
if (-not [System.IO.Path]::IsPathRooted($carlaRoot)) { $carlaRoot = Join-Path $projectRoot $carlaRoot }
$serverExe = Join-Path $carlaRoot 'CarlaUE4.exe'
$pythonExe = Join-Path $projectRoot '.venv-carla-0915\Scripts\python.exe'
$verifyScript = Join-Path $projectRoot 'scripts\verify_carla.py'
if (-not (Test-Path -LiteralPath $serverExe)) { throw "CARLA server not found: $serverExe" }
if (-not (Test-Path -LiteralPath $pythonExe)) { throw "CARLA Python environment not found: $pythonExe" }
$rpcPort = [int]$settings.port
$outputDir = Join-Path $projectRoot 'outputs\carla'
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
$attemptId = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ') + '_' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$verificationPath = Join-Path $outputDir ("startup_verification_$attemptId.json")
$listeners = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -in @($rpcPort, ($rpcPort + 1), ($rpcPort + 2)) })
if ($listeners.Count -eq 0) {
    $process = Start-Process -FilePath $serverExe -ArgumentList @('-quality-level=Low', '-RenderOffScreen', '-nosound', '-ResX=1280', '-ResY=720', "-carla-rpc-port=$rpcPort") -WorkingDirectory $carlaRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $outputDir 'server.stdout.log') -RedirectStandardError (Join-Path $outputDir 'server.stderr.log') -PassThru
    $process.Id | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $outputDir 'server_launcher.pid')
    Write-Output "Started CARLA launcher PID $($process.Id)"
} elseif (-not ($listeners | Where-Object { $_.LocalPort -eq $rpcPort })) {
    throw 'A required streaming port is occupied; no new server started.'
} else {
    Write-Output 'RPC port is already occupied; verifying the existing server.'
}
& $pythonExe $verifyScript --host $settings.host --port $rpcPort --expected-version $settings.expected_carla_version --startup-timeout $StartupTimeout --output $verificationPath
$verificationExitCode = $LASTEXITCODE
if (Test-Path -LiteralPath $verificationPath) {
    Copy-Item -LiteralPath $verificationPath -Destination (Join-Path $outputDir 'startup_verification.json') -Force
}
exit $verificationExitCode
