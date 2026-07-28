param(
    [ValidateSet("fast", "good", "all")]
    [string]$Components = "all",
    [ValidateSet("agents", "codex", "claude", "both", "all", "custom")]
    [string]$Target = "both",
    [string]$DefaultProfile = "",
    [string[]]$SkillDir = @()
)

$ErrorActionPreference = "Stop"
$python = Get-Command python -ErrorAction Stop
$arguments = @(
    (Join-Path $PSScriptRoot "install.py"),
    "--components", $Components,
    "--target", $Target
)
if ($DefaultProfile) {
    $arguments += @("--default-profile", $DefaultProfile)
}
foreach ($destination in $SkillDir) {
    $arguments += @("--skill-dir", $destination)
}
& $python.Source @arguments
exit $LASTEXITCODE
