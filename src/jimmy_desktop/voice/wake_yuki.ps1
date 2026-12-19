param([switch]$TestAudio)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
if ([string]::IsNullOrWhiteSpace($env:windir) -and -not [string]::IsNullOrWhiteSpace($env:SystemRoot)) {
    $env:windir = $env:SystemRoot
}

Add-Type -AssemblyName System.Speech
$culture = [Globalization.CultureInfo]::GetCultureInfo('en-US')
$engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($culture)

$specPath = Join-Path $PSScriptRoot 'wake_phrases.json'
$spec = Get-Content -Raw -Encoding UTF8 $specPath | ConvertFrom-Json

$seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$phrases = [Collections.Generic.List[string]]::new()

function Add-UniquePhrase([string]$p) {
    $clean = ($p -as [string]).Trim()
    if (-not [string]::IsNullOrWhiteSpace($clean) -and $seen.Add($clean)) {
        $phrases.Add($clean)
    }
}

$multiWordPrefixes = [Collections.Generic.List[string]]::new()
foreach ($prefix in $spec.wake) {
    $cleanPrefix = ($prefix -as [string]).Trim()
    $wordCount = ($cleanPrefix -split '\s+').Count
    if ($wordCount -ge 2) {
        $multiWordPrefixes.Add($cleanPrefix)
        Add-UniquePhrase $cleanPrefix
    }
}
foreach ($cmdList in $spec.commands.PSObject.Properties.Value) {
    foreach ($phrase in $cmdList) {
        $cleanPhrase = ($phrase -as [string]).Trim()
        if ([string]::IsNullOrWhiteSpace($cleanPhrase)) {
            continue
        }
        foreach ($prefix in $multiWordPrefixes) {
            Add-UniquePhrase "$prefix $cleanPhrase"
        }
    }
}
# Explicit multi-word stop phrases allowed without a wake prefix (NEVER add bare single-word commands).
foreach ($stopPhrase in @('stop listening', 'mia stop', 'mia ruko')) {
    Add-UniquePhrase $stopPhrase
}

$grammar = [System.Speech.Recognition.GrammarBuilder]::new()
$grammar.Culture = $culture
$grammar.Append([System.Speech.Recognition.Choices]::new($phrases.ToArray()))
$engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($grammar))

try {
    if ($TestAudio) {
        $voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
        try {
            foreach ($text in 'hey mia', 'hey mia open notepad', 'hey mia open calculator', 'stop listening') {
                $stream = [IO.MemoryStream]::new()
                try {
                    $voice.SetOutputToWaveStream($stream)
                    $voice.Speak($text)
                    $voice.SetOutputToNull()
                    $stream.Position = 0
                    $engine.SetInputToWaveStream($stream)
                    $r = $engine.Recognize()
                    if ($null -ne $r) {
                        Write-Output "$text => $($r.Text) $([Math]::Round($r.Confidence, 3))"
                    } else {
                        Write-Output "$text => <none> 0"
                    }
                    $engine.SetInputToNull()
                } finally {
                    $stream.Dispose()
                }
            }
        } finally {
            $voice.Dispose()
        }
        exit 0
    }

    $engine.SetInputToDefaultAudioDevice()
    [Console]::WriteLine('READY')
    [Console]::Out.Flush()
    while ($true) {
        $r = $engine.Recognize([TimeSpan]::FromSeconds(5))
        if ($null -ne $r) {
            $durMs = if ($null -ne $r.Audio) { $r.Audio.Duration.TotalMilliseconds } else { 0 }
            if ($durMs -lt 250) {
                continue
            }
            if ($r.Confidence -ge 0.78) {
                [Console]::WriteLine('HEARD ' + $r.Text)
                [Console]::Out.Flush()
            } elseif ($r.Confidence -ge 0.72) {
                [Console]::WriteLine('UNSURE ' + $r.Text)
                [Console]::Out.Flush()
            }
        }
    }
} finally {
    $engine.Dispose()
}
