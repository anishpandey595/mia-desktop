param(
    [switch]$Tray,
    [switch]$Studio,
    [switch]$Check
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $argsList = @("main.py")
    if ($Tray) { $argsList += "--tray" }
    if ($Studio) { $argsList += "--studio" }
    if ($Check) { $argsList += "--check" }
    python @argsList
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
