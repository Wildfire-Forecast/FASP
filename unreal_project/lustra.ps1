<#
Everything Lustra needs on the Unreal PC, without clicking through the editor.

  .\lustra.ps1 update  replace the code with the latest from GitHub, for a PC without git
  .\lustra.ps1 setup   install the plugin and Python packages, and build the level (once)
  .\lustra.ps1 build   only build the level again, after changing it
  .\lustra.ps1 check   start the level if needed, check it, save sample images
  .\lustra.ps1 run     start the level if needed, then the Lustra app
  .\lustra.ps1 forecast [-Flights 1] [-Seconds 480] [-Detector labels]
                       start the level if needed, fly the forecast test and score it
  .\lustra.ps1 dataset [-Pictures 2000]
                       start the level if needed, save training pictures with labels
#>
param(
    [Parameter(Mandatory)][ValidateSet("update", "setup", "build", "check", "run", "forecast", "dataset")][string]$Command,
    [string]$Branch = "main",
    [string]$EngineDir,
    [int]$Flights = 6,
    [int]$Seconds = 480,
    [int]$Pictures = 2000,
    [ValidateSet("yolo", "labels")][string]$Detector = "yolo"
)
$ErrorActionPreference = "Stop"

# pip stops with an error if a folder on the search path is on a locked drive.
$env:PATH = (($env:PATH -split ";") | Where-Object { $_ -and (Test-Path $_ -ErrorAction SilentlyContinue) }) -join ";"

$RepoRoot = Split-Path $PSScriptRoot
$Project = Join-Path $PSScriptRoot "LustraSim.uproject"
$Saved = Join-Path $PSScriptRoot "Saved"
$Settings = Join-Path $Saved "settings.json"
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ApiPort = 41451
$PluginUrl = "https://github.com/Cosys-Lab/Cosys-AirSim/releases/download/5.8-v4.0.0/AirSim_plugin_Windows_58_400.zip"
$PluginSha256 = "80b60ee13369e8fbf3c3ef97885bf8a264c9d0f116412109ce9b92f73a38a5ae"

function Find-Engine {
    if ($EngineDir) { return $EngineDir }
    $manifest = Join-Path $env:ProgramData "Epic\UnrealEngineLauncher\LauncherInstalled.dat"
    if (Test-Path $manifest) {
        $found = (Get-Content $manifest -Raw | ConvertFrom-Json).InstallationList |
            Where-Object { $_.AppName -eq "UE_5.8" } | Select-Object -First 1
        if ($found) { return $found.InstallLocation }
    }
    throw "Unreal Engine 5.8 not found. Install it from the Epic Games Launcher, or pass -EngineDir."
}

function Get-Editor {
    $editor = Join-Path (Find-Engine) "Engine\Binaries\Win64\UnrealEditor.exe"
    if (-not (Test-Path $editor)) { throw "No Unreal editor at $editor" }
    return $editor
}

function Update-Code {
    $download = Join-Path $Saved "update"
    Remove-Item $download -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $download | Out-Null
    $zip = Join-Path $download "code.zip"
    $url = "https://github.com/Wildfire-Forecast/FASP/archive/refs/heads/$Branch.zip"
    curl.exe --fail --silent --show-error --location --output $zip $url
    if ($LASTEXITCODE -ne 0) { throw "Could not download $url" }
    Expand-Archive $zip $download -Force
    $code = Get-ChildItem $download -Directory | Select-Object -First 1
    Copy-Item (Join-Path $code.FullName "*") $RepoRoot -Recurse -Force
    Remove-Item $download -Recurse -Force
    Write-Host "The code is now the latest of branch $Branch."
}

function Install-Plugin {
    $projectPlugins = Join-Path $PSScriptRoot "Plugins"
    $installed = @($projectPlugins, (Join-Path (Find-Engine) "Engine\Plugins")) | Where-Object { Test-Path $_ } |
        ForEach-Object { Get-ChildItem $_ -Recurse -Filter "AirSim.uplugin" } | Select-Object -First 1
    if ($installed) { return }

    # Inside the project, the plugin needs no administrator rights.
    Write-Host "Downloading the Cosys-AirSim plugin (515 MB)..."
    $zip = Join-Path $Saved "AirSim_plugin.zip"
    curl.exe --fail --location --output $zip $PluginUrl
    if ($LASTEXITCODE -ne 0) { throw "Could not download $PluginUrl" }
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $PluginSha256) {
        Remove-Item $zip
        throw "The plugin download doesn't match its published checksum."
    }
    $unpacked = Join-Path $Saved "AirSim_plugin"
    Expand-Archive $zip $unpacked -Force
    $descriptor = Get-ChildItem $unpacked -Recurse -Filter "AirSim.uplugin" | Select-Object -First 1
    if (-not $descriptor) { throw "No AirSim.uplugin in $zip" }
    New-Item -ItemType Directory -Force $projectPlugins | Out-Null
    Move-Item $descriptor.Directory.FullName (Join-Path $projectPlugins "AirSim")
    Remove-Item $zip
}

function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Failed: python $args" }
}

function Test-Simulator {
    $client = New-Object System.Net.Sockets.TcpClient
    try { $client.Connect("127.0.0.1", $ApiPort); return $true } catch { return $false } finally { $client.Dispose() }
}

function Start-Simulator {
    if (Test-Simulator) { return }
    if (-not (Test-Path $Settings)) { throw "Run '.\lustra.ps1 setup' first." }
    Write-Host "Starting the level. The first start compiles shaders and can take many minutes."
    $process = Start-Process (Get-Editor) -PassThru -ArgumentList @(
        "`"$Project`"", "/Game/Lustra/LustraWorld", "-game", "-windowed", "-ResX=960", "-ResY=540", "-log",
        "-settings=`"$Settings`""
    )
    while (-not (Test-Simulator)) {
        if ($process.HasExited) { throw "Unreal closed while starting. See $Saved\Logs\LustraSim.log" }
        Start-Sleep -Seconds 2
    }
}

function Stop-Simulator {
    $running = Get-CimInstance Win32_Process -Filter "Name = 'UnrealEditor.exe'" |
        Where-Object { $_.CommandLine -like "*LustraSim.uproject*" }
    foreach ($process in $running) {
        Stop-Process -Id $process.ProcessId -Force
        Wait-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
    }
}

function Build-Level($editor) {
    Stop-Simulator
    Invoke-Python -W ignore::RuntimeWarning -m lustra.sim.config $Settings
    $files = Join-Path $Saved "level"
    Invoke-Python -m lustra.world.export $files
    Write-Host "Building the level in Unreal. The editor opens and closes by itself."
    $result = Join-Path $Saved "lustra_build_result.txt"
    Remove-Item $result -ErrorAction SilentlyContinue
    $script = Join-Path $PSScriptRoot "Scripts\build_level.py"
    Start-Process $editor -Wait -ArgumentList @("`"$Project`"", "-ExecutePythonScript=`"$script`"")
    $text = if (Test-Path $result) { Get-Content $result -Raw } else { "The editor closed early. See $Saved\Logs\LustraSim.log" }
    if ($text.Trim() -ne "OK") { throw "Building the level failed:`n$text" }
}

Push-Location $RepoRoot
try {
    switch ($Command) {
        "update" { Update-Code }
        "setup" {
            $editor = Get-Editor
            New-Item -ItemType Directory -Force $Saved | Out-Null
            Install-Plugin
            if (-not (Test-Path $Python)) {
                python -m venv .venv
                if ($LASTEXITCODE -ne 0) { throw "Could not create .venv. Is Python 3 installed?" }
            }
            Invoke-Python -m pip install -r requirements.txt
            Build-Level $editor
            Write-Host "Done. Next: .\lustra.ps1 check"
        }
        "build" { Build-Level (Get-Editor); Write-Host "Done. Next: .\lustra.ps1 check" }
        "check" { Start-Simulator; Invoke-Python -m lustra.sim.check }
        "run" { Start-Simulator; Invoke-Python main.py }
        "forecast" {
            Start-Simulator
            $out = "captured_images\forecast_{0}_{1:yyyyMMdd_HHmm}" -f $Detector, (Get-Date)
            Invoke-Python -m lustra.accuracy.sim_forecast_test run $out --first-runs $Flights --seconds $Seconds --detector $Detector
            Write-Host "Saved in $out"
        }
        "dataset" { Start-Simulator; Invoke-Python -m lustra.sim.dataset --pictures $Pictures }
    }
} finally {
    Pop-Location
}
