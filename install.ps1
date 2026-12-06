#Requires -Version 5.1
<#
.SYNOPSIS
    Cascade LLM one-line installer for Windows (PowerShell 5.1+ / 7+).

.DESCRIPTION
    Installs the Cascade LLM gateway into a per-user directory, generates an
    .env with random admin/API keys, writes start.ps1 / stop.ps1 launchers and
    (unless -NoStart) starts the gateway and waits for /health.

    One-liner:
        irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex

    With options (the one-liner cannot pass arguments to iex):
        & ([scriptblock]::Create((irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1))) -Dir D:\cascade -Port 8080

.PARAMETER Dir
    Install directory. Default: $env:USERPROFILE\.cascade-llm

.PARAMETER Port
    HTTP port for the gateway. Default: 3000

.PARAMETER Version
    Release tag to install (e.g. v0.6.0). Default: latest

.PARAMETER FromSource
    Skip the release download and build from source with cargo.

.PARAMETER Wsl
    Delegate the install to install.sh inside WSL2 (Linux binary, native speed).

.PARAMETER NoStart
    Install and configure only; do not start the gateway.
#>
[CmdletBinding()]
param(
    [string]$Dir = $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.cascade-llm' } else { Join-Path $HOME '.cascade-llm' }),
    [int]$Port = 3000,
    [string]$Version = 'latest',
    [switch]$FromSource,
    [switch]$Wsl,
    [switch]$NoStart
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$script:CascadeRepo = 'netai369/cascade-llm'
$script:CascadeRawBase = 'https://raw.githubusercontent.com/netai369/cascade-llm/main'
$script:CascadeAsset = 'cascade-llm-windows-x86_64.exe'
$script:CascadeExe = 'cascade-llm.exe'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

function Write-CascadeStep([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-CascadeOk([string]$Message) {
    Write-Host "    $Message" -ForegroundColor Green
}

function Write-CascadeWarn([string]$Message) {
    Write-Host "    ! $Message" -ForegroundColor Yellow
}

function New-CascadeRandomHex([int]$Bytes = 32) {
    $buffer = New-Object byte[] $Bytes
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($buffer) } finally { $rng.Dispose() }
    ($buffer | ForEach-Object { $_.ToString('x2') }) -join ''
}

function Get-CascadeReleaseTag {
    if ($Version.Trim() -eq 'latest') { return 'latest' }
    $tag = $Version.Trim()
    if ($tag -notmatch '^v') { $tag = "v$tag" }
    return $tag
}

function Get-CascadeEnvValue([string]$Path, [string]$Key) {
    if (-not (Test-Path $Path)) { return $null }
    foreach ($line in Get-Content $Path) {
        $entry = $line.Trim()
        if ($entry.StartsWith($Key + '=')) {
            return $entry.Substring($Key.Length + 1).Trim().Trim([char[]]@('"', "'"))
        }
    }
    return $null
}

function Invoke-CascadeWslInstall {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw 'WSL is not installed. Run "wsl --install" first, or install without -Wsl.'
    }

    $bashArgs = @("--port $Port")
    if ($script:CascadeDirExplicit) {
        $wslDir = (& wsl.exe wslpath -u $Dir 2>$null | Select-Object -First 1)
        if ($wslDir) { $bashArgs += "--dir '$($wslDir.Trim())'" }
    }
    if ($Version.Trim() -ne 'latest') { $bashArgs += "--version '$(Get-CascadeReleaseTag)'" }
    if ($FromSource) { $bashArgs += '--from-source' }
    if ($NoStart) { $bashArgs += '--no-start' }

    $command = "curl -fsSL $script:CascadeRawBase/install.sh | bash -s -- $($bashArgs -join ' ')"
    Write-CascadeStep 'Delegating to install.sh inside WSL2'
    Write-Host "    $command"
    & wsl.exe -e bash -lc $command | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "WSL installation failed (exit code $LASTEXITCODE)."
    }
    Write-CascadeOk 'Installed inside WSL2.'
}

function Stop-CascadeProcess([string]$InstallDir) {
    $pidFile = Join-Path $InstallDir 'cascade-llm.pid'
    if (Test-Path $pidFile) {
        $processId = 0
        if ([int]::TryParse((Get-Content $pidFile -Raw).Trim(), [ref]$processId) -and $processId -gt 0) {
            Get-Process -Id $processId -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }

    $exe = Join-Path $InstallDir $script:CascadeExe
    Get-CimInstance Win32_Process -Filter "Name = '$script:CascadeExe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ExecutablePath -and ($_.ExecutablePath -ieq $exe) } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

function Install-CascadeFromRelease([string]$InstallDir) {
    $tag = Get-CascadeReleaseTag
    if ($tag -eq 'latest') {
        $baseUrl = "https://github.com/$script:CascadeRepo/releases/latest/download"
    } else {
        $baseUrl = "https://github.com/$script:CascadeRepo/releases/download/$tag"
    }
    $url = "$baseUrl/$script:CascadeAsset"
    $download = Join-Path ([System.IO.Path]::GetTempPath()) "$script:CascadeAsset.download"

    Write-CascadeStep "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $download -UseBasicParsing

    try {
        $sums = Join-Path ([System.IO.Path]::GetTempPath()) 'cascade-SHA256SUMS.txt'
        Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -OutFile $sums -UseBasicParsing
        $line = Get-Content $sums | Where-Object { $_ -match ([regex]::Escape($script:CascadeAsset) + '\s*$') } | Select-Object -First 1
        if ($line) {
            $expected = ($line -split '\s+')[0].ToLowerInvariant()
            $actual = (Get-FileHash -Path $download -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($expected -ne $actual) {
                Remove-Item $download -Force -ErrorAction SilentlyContinue
                throw "Checksum mismatch for $script:CascadeAsset (expected $expected, got $actual)."
            }
            Write-CascadeOk 'SHA256 checksum verified.'
        }
    } catch {
        if ($_.Exception.Message -like 'Checksum mismatch*') { throw }
        Write-CascadeWarn 'SHA256SUMS.txt unavailable; skipping checksum verification.'
    }

    $destination = Join-Path $InstallDir $script:CascadeExe
    Move-Item -Force $download $destination
    Write-CascadeOk "Installed $destination"
}

function Install-CascadeFromSource([string]$InstallDir) {
    $git = Get-Command git -ErrorAction SilentlyContinue
    $cargo = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $git -or -not $cargo) { return $false }

    $src = Join-Path $InstallDir 'src\cascade-llm'
    if (-not (Test-Path (Join-Path $src '.git'))) {
        if (Test-Path $src) { Remove-Item -Recurse -Force $src }
        New-Item -ItemType Directory -Force -Path (Split-Path $src -Parent) | Out-Null
        $tag = Get-CascadeReleaseTag
        if ($tag -eq 'latest') {
            & git clone --depth 1 "https://github.com/$script:CascadeRepo.git" $src 2>&1 | Out-Host
        } else {
            & git clone --depth 1 --branch $tag "https://github.com/$script:CascadeRepo.git" $src 2>&1 | Out-Host
        }
        if ($LASTEXITCODE -ne 0) { throw 'git clone failed.' }
    }

    Write-CascadeStep 'Building with cargo (the first build takes several minutes)'
    Push-Location $src
    try {
        & cargo build --release --bin cascade-llm 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'cargo build failed.' }
    } finally {
        Pop-Location
    }

    $built = Join-Path $src 'target\release\cascade-llm.exe'
    if (-not (Test-Path $built)) { throw "cargo did not produce $built." }
    Copy-Item -Force $built (Join-Path $InstallDir $script:CascadeExe)
    Write-CascadeOk "Built and installed $(Join-Path $InstallDir $script:CascadeExe)"
    return $true
}

function Request-CascadeWslFallback {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { return $false }
    Write-CascadeWarn 'No release binary and no native Rust toolchain are available.'
    $answer = Read-Host 'Install inside WSL2 instead? [y/N]'
    if ($answer -match '^(y|yes)$') {
        Invoke-CascadeWslInstall
        return $true
    }
    return $false
}

function New-CascadeEnvFile([string]$Path, [int]$InstallPort) {
    if (Test-Path $Path) {
        Write-CascadeWarn "Keeping existing configuration: $Path"
        return
    }

    $adminKey = New-CascadeRandomHex 32
    $apiKey = 'sk-cascade-' + (New-CascadeRandomHex 24)
    $stamp = Get-Date -Format 'yyyy-MM-dd'
    $content = @"
# Cascade LLM configuration - generated by install.ps1 on $stamp
CASCADE_STANDALONE=true
CASCADE_HOST=127.0.0.1
CASCADE_PORT=$InstallPort
CASCADE_ADMIN_KEY=$adminKey
CASCADE_API_KEY=$apiKey
CASCADE_DB=./cascade.db
CASCADE_USAGE_ENABLED=true

# Point these at your local OpenAI-compatible model server (Ollama by default).
LARGE_TEXT_URL=http://localhost:11434/v1/chat/completions
LARGE_MLLM_URL=http://localhost:11434/v1/chat/completions
SMALL_MLLM_URL=http://localhost:11434/v1/chat/completions
CASCADE_MODEL_NAME=cascade-hybrid-v1
MAIN_MODEL_NAME=llama3.2
SMALL_MODEL_NAME=llama3.2
"@

    [System.IO.File]::WriteAllText($Path, $content + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
    Write-CascadeOk "Generated $Path with random admin/API keys."
}

function Write-CascadeLaunchers([string]$InstallDir, [int]$InstallPort) {
    $start = @'
# Cascade LLM launcher (generated by install.ps1)
param([int]$Port = __PORT__)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $here 'cascade-llm.exe'
if (-not (Test-Path $exe)) { throw "cascade-llm.exe not found in $here - re-run install.ps1." }
$env:CASCADE_PORT = "$Port"
$proc = Start-Process -FilePath $exe -WorkingDirectory $here -PassThru
Set-Content -Path (Join-Path $here 'cascade-llm.pid') -Value $proc.Id -Encoding ASCII
Write-Host "Cascade started (PID $($proc.Id)). Health: http://127.0.0.1:$Port/health"
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    if ($proc.HasExited) { throw "cascade-llm exited with code $($proc.ExitCode)." }
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
        if ($response.StatusCode -eq 200) {
            Write-Host "Cascade is ready: http://127.0.0.1:$Port/" -ForegroundColor Green
            return
        }
    } catch { }
}
Write-Warning 'Health check timed out after 60s; the process is still running.'
'@

    $stop = @'
# Cascade LLM stop script (generated by install.ps1)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pidFile = Join-Path $here 'cascade-llm.pid'
$stopped = $false
if (Test-Path $pidFile) {
    $processId = 0
    if ([int]::TryParse((Get-Content $pidFile -Raw).Trim(), [ref]$processId) -and $processId -gt 0) {
        if (Get-Process -Id $processId -ErrorAction SilentlyContinue) {
            Stop-Process -Id $processId -Force
            $stopped = $true
        }
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}
$exe = Join-Path $here 'cascade-llm.exe'
Get-CimInstance Win32_Process -Filter "Name = 'cascade-llm.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.ExecutablePath -and ($_.ExecutablePath -ieq $exe) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $stopped = $true }
if ($stopped) { Write-Host 'Cascade stopped.' } else { Write-Host 'Cascade was not running.' }
'@

    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path $InstallDir 'start.ps1'), $start.Replace('__PORT__', "$InstallPort"), $utf8)
    [System.IO.File]::WriteAllText((Join-Path $InstallDir 'stop.ps1'), $stop, $utf8)
    Write-CascadeOk 'Created start.ps1 and stop.ps1.'
}

function Wait-CascadeHealth([string]$BaseUrl, $Process, [int]$TimeoutSec = 90) {
    Write-CascadeStep "Waiting for $BaseUrl/health"
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) {
            throw "cascade-llm exited during startup (exit code $($Process.ExitCode))."
        }
        try {
            $response = Invoke-WebRequest -Uri "$BaseUrl/health" -UseBasicParsing -TimeoutSec 3
            if ($response.StatusCode -eq 200) {
                Write-CascadeOk 'Gateway is healthy.'
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 1000
    }
    throw "Health check did not pass within $TimeoutSec seconds. Check the cascade-llm console window for errors."
}

function Start-CascadeProcess([string]$InstallDir, [int]$InstallPort) {
    $exe = Join-Path $InstallDir $script:CascadeExe
    if (-not (Test-Path $exe)) { throw "Missing $exe - re-run install.ps1." }

    $env:CASCADE_PORT = "$InstallPort"
    Write-CascadeStep "Starting $exe"
    $proc = Start-Process -FilePath $exe -WorkingDirectory $InstallDir -PassThru
    Set-Content -Path (Join-Path $InstallDir 'cascade-llm.pid') -Value $proc.Id -Encoding ASCII
    Write-CascadeOk "Started (PID $($proc.Id))."
    Wait-CascadeHealth -BaseUrl "http://127.0.0.1:$InstallPort" -Process $proc
}

function Show-CascadeSummary([string]$InstallDir, [int]$InstallPort) {
    $envFile = Join-Path $InstallDir '.env'
    $apiKey = Get-CascadeEnvValue $envFile 'CASCADE_API_KEY'
    $adminKey = Get-CascadeEnvValue $envFile 'CASCADE_ADMIN_KEY'
    $startScript = Join-Path $InstallDir 'start.ps1'
    $stopScript = Join-Path $InstallDir 'stop.ps1'

    Write-Host ''
    Write-Host 'Cascade LLM is installed.' -ForegroundColor Green
    Write-Host "  Directory : $InstallDir"
    Write-Host "  Console   : http://127.0.0.1:$InstallPort/"
    Write-Host "  Health    : http://127.0.0.1:$InstallPort/health"
    Write-Host "  API base  : http://127.0.0.1:$InstallPort/v1"
    if ($apiKey) { Write-Host "  API key   : $apiKey" }
    if ($adminKey) { Write-Host "  Admin key : $adminKey  (header: x-cascade-admin-key)" }
    Write-Host "  Config    : $envFile"
    Write-Host "  Start     : powershell -ExecutionPolicy Bypass -File `"$startScript`""
    Write-Host "  Stop      : powershell -ExecutionPolicy Bypass -File `"$stopScript`""
    Write-Host ''
}

try {
    $script:CascadeDirExplicit = $PSBoundParameters.ContainsKey('Dir')
    if ($Wsl) {
        Invoke-CascadeWslInstall
        return
    }

    if ($Port -lt 1 -or $Port -gt 65535) { throw "Invalid -Port '$Port'." }

    $installDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir)
    Write-CascadeStep 'Cascade LLM installer'
    Write-Host "    directory : $installDir"
    Write-Host "    port      : $Port"
    Write-Host "    version   : $(Get-CascadeReleaseTag)"

    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    Stop-CascadeProcess $installDir

    $installed = $false
    if (-not $FromSource) {
        try {
            Install-CascadeFromRelease $installDir
            $installed = $true
        } catch {
            Write-CascadeWarn "Release download failed: $($_.Exception.Message)"
        }
    }

    if (-not $installed) {
        Write-CascadeStep 'Falling back to a source build'
        if (-not (Install-CascadeFromSource $installDir)) {
            if (-not (Request-CascadeWslFallback)) {
                throw "No release binary could be installed and no Rust toolchain was found. Install Rust from https://rustup.rs and re-run with -FromSource, or run 'wsl --install' and re-run with -Wsl."
            }
            return
        }
    }

    New-CascadeEnvFile (Join-Path $installDir '.env') $Port
    Write-CascadeLaunchers $installDir $Port

    if ($NoStart) {
        Write-CascadeStep 'Skipping start (-NoStart)'
    } else {
        Start-CascadeProcess $installDir $Port
    }

    Show-CascadeSummary $installDir $Port
} catch {
    Write-Host ''
    Write-Host "Installation failed: $($_.Exception.Message)" -ForegroundColor Red
    throw
}
