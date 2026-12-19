$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
if ([string]::IsNullOrWhiteSpace($env:windir) -and -not [string]::IsNullOrWhiteSpace($env:SystemRoot)) {
    $env:windir = $env:SystemRoot
}

$text = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($text)) {
    exit 0
}

Add-Type -AssemblyName System.Speech
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$ms = [IO.MemoryStream]::new()

try {
    foreach ($hint in 'Heera', 'Zira') {
        $match = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Name -like "*$hint*" } | Select-Object -First 1
        if ($null -ne $match) {
            $synth.SelectVoice($match.VoiceInfo.Name)
            break
        }
    }
    $synth.Rate = 0
    $synth.Volume = 100
    $synth.SetOutputToWaveStream($ms)
    $synth.Speak($text)
    $synth.SetOutputToNull()
    [Console]::Write([Convert]::ToBase64String($ms.ToArray()))
} finally {
    $synth.Dispose()
    $ms.Dispose()
}
