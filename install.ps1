param(
    [ValidateSet("fast", "good", "all")]
    [string]$Components = "all",
    [ValidateSet("agents", "codex", "both")]
    [string]$Target = "both",
    [string]$DefaultProfile = ""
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
& $python.Source @arguments
exit $LASTEXITCODE
