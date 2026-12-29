param(
    [string]$HostAddr = "0.0.0.0",
    [int]$Port = 8027,
    [string]$Passcode = "",
    [int]$MaxTrials = 8
)

$ErrorActionPreference = "Stop"

# 1. Resolve Python 3.11 runtime & Py3.7 worker
if ($env:SIM_MCP_PYTHON -and $env:SIM_MCP_PYTHON.Trim() -ne "") {
    $McpPython = $env:SIM_MCP_PYTHON.Trim()
} else {
    $McpPython = "python"
}

if (-not $env:SIM_WORKER_PY -or $env:SIM_WORKER_PY.Trim() -eq "") {
    $env:SIM_WORKER_PY = "python"
}

if ($Passcode -and $Passcode.Trim() -ne "") {
    $env:SIM_WORKBENCH_OPT_PASSCODE = $Passcode.Trim()
} elseif (-not $env:SIM_WORKBENCH_OPT_PASSCODE -or $env:SIM_WORKBENCH_OPT_PASSCODE.Trim() -eq "") {
    $env:SIM_WORKBENCH_OPT_PASSCODE = "opt2026"
}

$env:SIM_WORKBENCH_MAX_TRIALS = "$MaxTrials"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONDONTWRITEBYTECODE = "1"

if ($env:SIM_SECTOR_DIR -and $env:SIM_SECTOR_DIR.Trim() -ne "") {
    $env:SIM_SECTOR_DIR = $env:SIM_SECTOR_DIR.Trim()
}

# 2. Detect active non-loopback IPv4 LAN addresses
$LanIps = @()
try {
    $NetIps = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.AddressState -eq "Preferred"
        } |
        Select-Object -ExpandProperty IPAddress
    if ($NetIps) {
        $LanIps += $NetIps
    }
} catch {
    # Fallback below
}

if ($LanIps.Count -eq 0) {
    try {
        $HostIps = [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
            Where-Object {
                $_.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and
                $_.IPAddressToString -notlike "127.*" -and
                $_.IPAddressToString -notlike "169.254.*"
            } |
            ForEach-Object { $_.IPAddressToString }
        if ($HostIps) {
            $LanIps += $HostIps
        }
    } catch {
        # Ignore DNS fallback failure
    }
}

$LanIps = $LanIps | Sort-Object -Unique

# 3. Print connection details & firewall hint
Write-Host ""
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  3D Reservoir Simulation & Optimization LAN Workbench" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ("  Python 3.11 Runtime : {0}" -f $McpPython)
Write-Host ("  Worker Python 3.7   : {0}" -f $env:SIM_WORKER_PY)
if ($env:SIM_SECTOR_DIR) {
    Write-Host ("  Sector Dir Override : {0}" -f $env:SIM_SECTOR_DIR)
}
Write-Host ("  Sandbox Max Trials  : {0} (< 500 MB cap)" -f $env:SIM_WORKBENCH_MAX_TRIALS)
Write-Host ("  Opt Submit Passcode : {0}" -f $env:SIM_WORKBENCH_OPT_PASSCODE)
Write-Host ""
Write-Host ("  Local URL           : http://127.0.0.1:{0}/" -f $Port) -ForegroundColor White
if ($LanIps.Count -gt 0) {
    foreach ($ip in $LanIps) {
        Write-Host ("  LAN Share URL       : http://{0}:{1}/" -f $ip, $Port) -ForegroundColor Yellow
    }
} else {
    Write-Host "  LAN Share URL       : (No active non-loopback IPv4 address detected)" -ForegroundColor DarkYellow
}
Write-Host ""
Write-Host "  Windows Firewall Hint (run as Administrator if colleagues cannot connect):" -ForegroundColor Gray
Write-Host ("  New-NetFirewallRule -DisplayName `"ResSim Workbench {0}`" -Direction Inbound -LocalPort {0} -Protocol TCP -Action Allow" -f $Port) -ForegroundColor DarkCyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ""

# 4. Launch uvicorn cleanly inside tools/sim_mcp
Push-Location $PSScriptRoot
try {
    if ($env:PYTHONPATH -and $env:PYTHONPATH.Trim() -ne "") {
        $env:PYTHONPATH = "$PSScriptRoot;$($env:PYTHONPATH)"
    } else {
        $env:PYTHONPATH = $PSScriptRoot
    }
    & $McpPython -B -m uvicorn workbench_server:app --host $HostAddr --port $Port
} finally {
    Pop-Location
}
