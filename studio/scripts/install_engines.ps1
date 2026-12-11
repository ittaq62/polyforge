# Polyforge - downloads and unpacks the two portable engines into engines\ :
#   * TRELLIS.2 Windows build (IgorAherne/TRELLIS.2-stableprojectorz v24, MIT) -> engines\trellis2
#   * Blender 5.2.5 LTS portable (GPL)                                      -> engines\blender
# Called by Installer.bat. Safe to run again: whatever is already installed is skipped.
# Every archive is checked against its SHA-256 before it is unpacked.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Engines = Join-Path $Root 'engines'
$Downloads = Join-Path $Engines '_downloads'

$Trellis = @{
    Url    = 'https://github.com/IgorAherne/TRELLIS.2-stableprojectorz/releases/download/latest/trellis2-stableprojectorz_v24.zip'
    File   = 'trellis2-stableprojectorz_v24.zip'
    Sha256 = 'd886b1f5524920b9dc17bf8b09ce048f91444b140cf52e276fafce7d268004f1'
}
$Blender = @{
    Url    = 'https://download.blender.org/release/Blender5.2/blender-5.2.5-windows-x64.zip'
    File   = 'blender-5.2.5-windows-x64.zip'
    Sha256 = '1fad54a676c3bb08fdcb5a2ae1eaaf02f8c492af02bd5ca292bcdbb28b6bb29a'
    Folder = 'blender-5.2.5-windows-x64'
}

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "[polyforge] $Message"
}

function Test-Sha256([string]$Path, [string]$Expected) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLower() -eq $Expected
}

function Get-Archive($Spec) {
    $dest = Join-Path $Downloads $Spec.File
    if ((Test-Path -LiteralPath $dest) -and (Test-Sha256 $dest $Spec.Sha256)) {
        Write-Host "  deja telecharge : $($Spec.File)"
        return $dest
    }
    New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
    $part = "$dest.part"
    if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
    Write-Host "  telechargement de $($Spec.Url)"
    $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
    if (Test-Path -LiteralPath $curl) {
        & $curl -L --fail --retry 5 --retry-delay 5 -o $part $Spec.Url
        if ($LASTEXITCODE -ne 0) {
            throw "Echec du telechargement de $($Spec.File) (code $LASTEXITCODE). Verifie ta connexion et relance Installer.bat."
        }
    } else {
        Invoke-WebRequest -Uri $Spec.Url -OutFile $part -UseBasicParsing
    }
    Write-Host '  verification de l''empreinte SHA-256...'
    if (-not (Test-Sha256 $part $Spec.Sha256)) {
        Remove-Item -LiteralPath $part -Force
        throw "Le fichier $($Spec.File) telecharge ne correspond pas a la version attendue (empreinte SHA-256). Relance Installer.bat."
    }
    Move-Item -LiteralPath $part -Destination $dest -Force
    return $dest
}

function Expand-Zip([string]$Zip, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (Test-Path -LiteralPath $tar) {
        & $tar -xf $Zip -C $Destination
        if ($LASTEXITCODE -ne 0) { throw "Echec de l'extraction de $Zip (code $LASTEXITCODE)." }
    } else {
        Expand-Archive -LiteralPath $Zip -DestinationPath $Destination -Force
    }
}

# ---------------------------------------------------------------- checks
$drive = Get-PSDrive -Name $Root.Substring(0, 1) -ErrorAction SilentlyContinue
if ($drive -and $drive.Free -lt 50GB) {
    Write-Host ("[polyforge] Attention : {0:N0} Go libres sur {1}:, l'installation complete occupe environ 47 Go." -f ($drive.Free / 1GB), $drive.Name)
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host '[polyforge] Attention : aucune carte NVIDIA detectee (nvidia-smi absent). Polyforge a besoin d''une carte NVIDIA avec un pilote a jour.'
}

# ---------------------------------------------------------------- TRELLIS.2
$trellisDir = Join-Path $Engines 'trellis2'
$trellisDone = Join-Path $trellisDir '.extracted'
Write-Step 'Moteur 3D TRELLIS.2 (version Windows portable, licence MIT)'
if ((Test-Path -LiteralPath $trellisDone) -or (Test-Path -LiteralPath (Join-Path $trellisDir 'code\venv\Scripts\python.exe'))) {
    Write-Host '  deja installe'
} else {
    $zip = Get-Archive $Trellis
    Write-Host '  extraction (quelques minutes)...'
    Expand-Zip $zip $trellisDir
    if (-not (Test-Path -LiteralPath (Join-Path $trellisDir 'tools\ensure-installed.bat'))) {
        throw 'Archive TRELLIS.2 inattendue : tools\ensure-installed.bat est absent.'
    }
    Set-Content -LiteralPath $trellisDone -Value $Trellis.File -Encoding ASCII
    Remove-Item -LiteralPath $zip -Force
    Write-Host '  ok'
}

# ---------------------------------------------------------------- Blender
$blenderDir = Join-Path $Engines 'blender'
Write-Step 'Blender 5.2 LTS (portable, licence GPL)'
if (Test-Path -LiteralPath (Join-Path $blenderDir 'blender.exe')) {
    Write-Host '  deja installe'
} else {
    $zip = Get-Archive $Blender
    $tmp = Join-Path $Engines '_blender_tmp'
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
    Write-Host '  extraction...'
    Expand-Zip $zip $tmp
    $inner = Join-Path $tmp $Blender.Folder
    if (-not (Test-Path -LiteralPath (Join-Path $inner 'blender.exe'))) {
        throw "Archive Blender inattendue : $($Blender.Folder)\blender.exe est absent."
    }
    if (Test-Path -LiteralPath $blenderDir) { Remove-Item -LiteralPath $blenderDir -Recurse -Force }
    Move-Item -LiteralPath $inner -Destination $blenderDir
    Remove-Item -LiteralPath $tmp -Recurse -Force
    Remove-Item -LiteralPath $zip -Force
    Write-Host '  ok'
}

Write-Step 'Moteurs prets.'
exit 0
