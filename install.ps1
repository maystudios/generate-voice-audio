param(
    [ValidateSet("fast", "reference-cloning", "voice-design")]
    [string[]]$Features = @(),
    [ValidateSet("", "fast", "good", "all")]
    [string]$Components = "",
    [ValidateSet("auto", "kokoro", "supertonic")]
    [string]$FastProvider = "auto",
    [ValidateSet("agents", "codex", "claude", "both", "all", "custom")]
    [string]$Target = "both",
    [string]$DefaultProfile = "",
    [string[]]$SkillDir = @(),
    [switch]$Plan,
    [switch]$ConfirmDownload
)

$ErrorActionPreference = "Stop"
$python = Get-Command python -ErrorAction Stop
$arguments = @(
    (Join-Path $PSScriptRoot "install.py"),
    "--target", $Target,
    "--fast-provider", $FastProvider
)
if ($Features.Count -gt 0 -and $Components) {
    throw "Use either -Features or the deprecated -Components option, not both."
}
if ($Features.Count -gt 0) {
    $arguments += "--features"
    $arguments += $Features
}
elseif ($Components) {
    $arguments += @("--components", $Components)
}
else {
    throw "Choose at least one capability with -Features."
}
if ($Plan) {
    $arguments += "--plan"
}
if ($ConfirmDownload) {
    $arguments += "--confirm-download"
}
if ($DefaultProfile) {
    $arguments += @("--default-profile", $DefaultProfile)
}
foreach ($destination in $SkillDir) {
    $arguments += @("--skill-dir", $destination)
}
& $python.Source @arguments
exit $LASTEXITCODE
