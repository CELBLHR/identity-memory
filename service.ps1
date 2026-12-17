# 人物身份记忆 Demo 启停脚本（Windows PowerShell 5.1）
# 用法：powershell -ExecutionPolicy Bypass -File service.ps1 start|stop|status
param([Parameter(Position = 0)][string]$Action = "start")

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "F:\miniconda3\envs\ai-eval-platform\python.exe"
$PidFile = Join-Path $Root "data\server.pid"
$OutLog = Join-Path $Root "data\server.out.log"
$ErrLog = Join-Path $Root "data\server.err.log"
$Port = 8899

function Get-ServerPid {
    if (-not (Test-Path $PidFile)) { return 0 }
    $raw = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if (-not $raw) { return 0 }
    $proc = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
    if ($proc) { return [int]$raw }
    return 0
}

function Test-Port {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $client.Connect("127.0.0.1", $Port)
        $client.Close()
        return $true
    } catch { return $false }
}

switch ($Action) {
    "start" {
        $pidValue = Get-ServerPid
        if ($pidValue -gt 0 -and (Test-Port)) {
            Write-Output "ALREADY RUNNING pid=$pidValue port=$Port"
            exit 0
        }
        if (Test-Port) {
            Write-Output "PORT BUSY: 8899 已被其他进程占用"
            exit 2
        }
        $proc = Start-Process -FilePath $Python -ArgumentList "app.py" `
            -WorkingDirectory $Root -WindowStyle Hidden `
            -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -PassThru
        $proc.Id | Set-Content -Path $PidFile -Encoding ASCII
        Start-Sleep -Seconds 2
        if (Test-Port) {
            Write-Output "STARTED pid=$($proc.Id) port=$Port"
        } else {
            Write-Output "START FAILED，查看 $ErrLog"
            exit 1
        }
    }
    "stop" {
        $pidValue = Get-ServerPid
        if ($pidValue -le 0) {
            Remove-Item $PidFile -ErrorAction SilentlyContinue
            Write-Output "NOT RUNNING"
            exit 0
        }
        Stop-Process -Id $pidValue -Force -ErrorAction SilentlyContinue
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        Write-Output "STOPPED pid=$pidValue"
    }
    "status" {
        $pidValue = Get-ServerPid
        if ($pidValue -gt 0 -and (Test-Port)) {
            Write-Output "RUNNING pid=$pidValue port=$Port"
        } else {
            Write-Output "DOWN"
        }
    }
    default {
        Write-Output "用法：service.ps1 start|stop|status"
        exit 2
    }
}
