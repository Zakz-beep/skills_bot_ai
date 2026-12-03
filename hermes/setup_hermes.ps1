<#
.SYNOPSIS
    Safe, idempotent setup for Hermes Agent personalization & Telegram gateway.
.DESCRIPTION
    Initializes ~/.hermes/ with config.yaml, SOUL.md, memories/USER.md, skills/,
    and creates ~/.hermes/.env from .env.telegram.example only if missing.
#>
param(
    [switch]$ForceConfig,
    [switch]$ForcePersona
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$HermesHome = Join-Path $env:USERPROFILE ".hermes"
$MemoriesDir = Join-Path $HermesHome "memories"
$SkillsDest = Join-Path $HermesHome "skills"

New-Item -ItemType Directory -Force $HermesHome, $MemoriesDir, $SkillsDest | Out-Null

# 1. config.yaml
$ConfigDest = Join-Path $HermesHome "config.yaml"
if ($ForceConfig -or -not (Test-Path $ConfigDest)) {
    Copy-Item (Join-Path $PSScriptRoot "config.yaml.template") $ConfigDest -Force
    Write-Host "[OK] Installed $ConfigDest"
} else {
    Write-Host "[SKIP] $ConfigDest already exists (use -ForceConfig to overwrite)"
}

# 2. SOUL.md & memories/USER.md
$SoulDest = Join-Path $HermesHome "SOUL.md"
if ($ForcePersona -or -not (Test-Path $SoulDest)) {
    Copy-Item (Join-Path $PSScriptRoot "SOUL.md") $SoulDest -Force
    Write-Host "[OK] Installed $SoulDest"
} else {
    Write-Host "[SKIP] $SoulDest already exists (use -ForcePersona to overwrite)"
}

$UserDest = Join-Path $MemoriesDir "USER.md"
if ($ForcePersona -or -not (Test-Path $UserDest)) {
    Copy-Item (Join-Path $PSScriptRoot "USER.md") $UserDest -Force
    Write-Host "[OK] Installed $UserDest"
} else {
    Write-Host "[SKIP] $UserDest already exists (use -ForcePersona to overwrite)"
}

# 3. Sync skills
$SkillsSrc = Join-Path $RepoRoot "skills"
Get-ChildItem $SkillsSrc -Directory | ForEach-Object {
    $dest = Join-Path $SkillsDest $_.Name
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item (Join-Path $_.FullName "SKILL.md") (Join-Path $dest "SKILL.md") -Force
    Write-Host "[OK] Synced skill: $($_.Name)"
}

Write-Host "`nNext steps (no .env file created):"
Write-Host "  1. Set model.api_key in $ConfigDest or set user/session env vars (OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_ALLOWED_USERS, TELEGRAM_HOME_CHANNEL)"
Write-Host "  2. Start Telegram gateway:"
Write-Host '     & "C:\Users\Akbar Alviansyah\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe" "C:\Users\Akbar Alviansyah\AppData\Local\hermes\hermes-agent\cli.py" gateway run'
