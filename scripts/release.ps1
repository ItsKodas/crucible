# Publish a new release of Crucible: sets the version, builds, tags it, and puts crucible.exe
# on a GitHub release (which the game's updater picks up).
#   .\scripts\release.ps1 0.2.0 "What's new"
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$Notes = ""
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "Give the version as 1.2.3" }
if (git status --porcelain) { throw "Commit your work first: the release is built from what is committed" }

# The version, in Cargo.toml (the [package] one: the first).
$toml = Get-Content Cargo.toml -Raw
$toml = [regex]::Replace($toml, '(?m)^version = "[^"]*"', "version = `"$Version`"", 1)
Set-Content Cargo.toml $toml -NoNewline

cargo build --release
if ($LASTEXITCODE -ne 0) { throw "The build failed" }
# (Piped, so PowerShell waits for it and keeps what it prints: it is a windowed program.)
$built = (& .\target\release\crucible.exe --version | Out-String).Trim()
if ($built -ne "Crucible v$Version") { throw "Built $built, expected v$Version" }

git add Cargo.toml Cargo.lock
git commit -m "Release v$Version"
git tag "v$Version"
git push
git push origin "v$Version"

if ($Notes -eq "") {
    gh release create "v$Version" .\target\release\crucible.exe --title "Crucible v$Version" --generate-notes
} else {
    gh release create "v$Version" .\target\release\crucible.exe --title "Crucible v$Version" --notes $Notes
}
Write-Host "Released Crucible v$Version"
