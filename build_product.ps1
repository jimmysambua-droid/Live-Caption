param(
    [switch]$SkipDependencyInstall
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$baseModel = Join-Path $projectRoot "models\faster-whisper-base.en"
$mediumModel = Join-Path $projectRoot "models\faster-whisper-medium.en"
$distDirectory = Join-Path $projectRoot "dist"
$productDirectory = Join-Path $distDirectory "PandaLiveCaption"
$archive = Join-Path $distDirectory "PandaLiveCaption.zip"
$installer = Join-Path $distDirectory "PandaLiveCaptionSetup.exe"
$installerScript = Join-Path $projectRoot "installer\PandaLiveCaption.iss"
$innoCandidates = @(
    (Join-Path $projectRoot "build\InnoSetup\ISCC.exe"),
    "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 7\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
)
$innoCompiler = $innoCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python was not found at $python. Create the .venv and install requirements first."
}
if (-not (Test-Path -LiteralPath (Join-Path $baseModel "model.bin"))) {
    throw "The base.en fallback model is missing. Download it with: .\.venv\Scripts\python.exe download_model.py --model base.en"
}
if (-not (Test-Path -LiteralPath (Join-Path $mediumModel "model.bin"))) {
    throw "The medium.en sentence correction model is missing. Download it with: .\.venv\Scripts\python.exe download_model.py --model medium.en"
}

function Remove-GeneratedDirectory([string]$target, [string]$parent) {
    $resolvedParent = [IO.Path]::GetFullPath($parent).TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
    $resolvedTarget = [IO.Path]::GetFullPath($target).TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
    if (-not $resolvedTarget.StartsWith($resolvedParent, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove a generated path outside its output folder: $target"
    }
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

Push-Location $projectRoot
try {
    if (-not $SkipDependencyInstall) {
        & $python -m pip install pyinstaller
        if ($LASTEXITCODE -ne 0) { throw "Could not install PyInstaller in the project environment." }
    }

    $pyinstallerArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name", "PandaLiveCaption",
        "--distpath", $distDirectory,
        "--workpath", (Join-Path $projectRoot "build"),
        "--icon", (Join-Path $projectRoot "assets\panda.ico"),
        "--add-data", "assets;assets",
        "--add-data", "models\faster-whisper-base.en;models\faster-whisper-base.en",
        "--add-data", "models\faster-whisper-medium.en;models\faster-whisper-medium.en",
        "--collect-all", "faster_whisper",
        "--collect-all", "ctranslate2",
        "--collect-all", "av",
        "--collect-all", "tokenizers",
        "--collect-all", "pynput",
        "--collect-all", "soundcard",
        "--collect-all", "websocket",
        "--collect-all", "pyperclip",
        "main.py"
    )
    Remove-GeneratedDirectory $productDirectory $distDirectory
    & $python @pyinstallerArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller did not finish successfully." }

    $productReadme = @'
Panda Live Caption
==================

Run PandaLiveCaption.exe. Python is not needed on the computer that runs this folder.

The package includes the local English base.en and medium.en models. The app
uses base.en for fast live captions and medium.en to revise sentences after
pauses. The installer places both models beside the app in its internal
application data folder, where the model selector expects them.

For Nemotron 3.5 streaming on a target computer, open PowerShell and run:

iex "& {$(irm https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.ps1)} -Backend cpu"

Close and reopen PowerShell, then run:

nemo-speech pull nemotron-3.5

Restart Panda Live Caption after the download. Nemotron then runs locally
without internet; until it is installed, the app uses the bundled base.en model.

Use the gear button to choose system audio, microphone, or both. The default
start/stop shortcut is Ctrl+Alt+S; the transcript paste shortcut is Ctrl+Alt+V.
'@
    Set-Content -LiteralPath (Join-Path $productDirectory "README.txt") -Value $productReadme -Encoding UTF8

    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
    Compress-Archive -Path (Join-Path $productDirectory "*") -DestinationPath $archive -CompressionLevel Optimal

    if (-not (Test-Path -LiteralPath $installerScript)) {
        throw "Inno Setup recipe is missing: $installerScript"
    }
    if (-not $innoCompiler) {
        throw "Inno Setup Compiler is required. Install it, then run this build again."
    }
    if (Test-Path -LiteralPath $installer) { Remove-Item -LiteralPath $installer -Force }
    $innoArgs = @("/DProductDir=$productDirectory", $installerScript)
    & $innoCompiler @innoArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $installer)) {
        throw "Inno Setup did not create the installer successfully."
    }

    Write-Output "Product folder: $productDirectory"
    Write-Output "Shareable archive: $archive"
    Write-Output "Windows installer: $installer"
}
finally {
    Pop-Location
}
