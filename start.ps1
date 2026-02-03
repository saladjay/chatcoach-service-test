$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Python venv not found: $python"
}

$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line) { return }
        if ($line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { return }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        if ($key) { Set-Item -Path ("Env:" + $key) -Value $val }
    }
}

Write-Host "Open in browser: http://127.0.0.1:8889/"

$logLevel = if ($env:LOG_LEVEL) { $env:LOG_LEVEL } else { "info" }
Write-Host "Uvicorn log level: $logLevel"

& $python -m uvicorn main:app --reload --port 8889 --host 0.0.0.0 --log-level $logLevel