[CmdletBinding()]
param(
    [string[]]$Models, [switch]$All, [switch]$AppOnly, [string]$OfflineFolder, [string]$Release,
    [string]$BundleFolder, [string]$ExportRelease, [string]$SdxlModels, [switch]$LamaCuda,
    [ValidateSet('auto','cu118','cu128')][string]$Cuda = 'auto'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$catalog = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'catalog.json') -Raw -Encoding UTF8 | ConvertFrom-Json).PSObject.Properties
if (-not $Models -and -not $All -and -not $AppOnly) {
    Write-Host "`nУстановка Fooocus Nova в $root"
    Write-Host "Независимый форк Fooocus. Не является официальным продуктом команды Fooocus.`n"
    Write-Host '1. Скачать все модели'
    Write-Host '2. Выбрать модели'
    Write-Host '3. Установить офлайн из локальной папки'
    Write-Host '4. Установить программу, а модели скачивать при первом действии'
    $mode = if ($OfflineFolder) {'3'} else {Read-Host 'Введите 1–4 (Enter — вариант 4)'}
    if (-not $mode) {$mode = '4'}
    if ($mode -notin '1','2','3','4') {throw 'Неизвестный режим'}
    if ($mode -eq '3' -and -not $OfflineFolder) {$OfflineFolder = (Read-Host 'Папка комплекта (с assets и runtime)').Trim('"')}
    if ($mode -eq '1') {$All = $true} elseif ($mode -eq '4') {$AppOnly = $true} else {
        $items = @($catalog)
        for ($i=0; $i -lt $items.Count; $i++) { Write-Host "$($i+1). $($items[$i].Value)" }
        $inputModels = Read-Host 'Номера через запятую, all для всех, Enter для состава офлайн-комплекта'
        if (-not $inputModels -and $OfflineFolder -and (Test-Path -LiteralPath (Join-Path $OfflineFolder 'selection.json'))) {
            $inputModels = 'kit'
        }
        if ($inputModels -eq 'kit' -and $OfflineFolder) {
            $Models = (Get-Content -LiteralPath (Join-Path $OfflineFolder 'selection.json') -Raw | ConvertFrom-Json)
        } elseif ($inputModels -eq 'all') {$All = $true} else {
            $Models = foreach ($num in ($inputModels -split '[,\s]+' | Where-Object {$_})) {
                if ($num -notmatch '^\d+$' -or [int]$num -lt 1 -or [int]$num -gt $items.Count) {throw "Неизвестный номер: $num"}
                $items[[int]$num-1].Name
            }
        }
    }
    if ($mode -in '1','2' -and -not $Release) {$Release = Read-Host 'URL вашего GitHub Release (Enter для официальных источников)'}
}
if ($AppOnly -and ($All -or $Models -or $BundleFolder -or $ExportRelease)) {throw 'Для -AppOnly не задавайте модели и выгрузку комплекта'}
if ($All -and $Models) {throw 'Выберите -All или -Models'}
$selected = if ($All) { @('all') } else { @($Models -split ',' | ForEach-Object {$_.Trim()} | Where-Object {$_}) }
if (-not $AppOnly -and -not $selected) {throw 'Выберите хотя бы одну модель'}
foreach ($name in $selected) {if ($name -ne 'all' -and $name -notin $catalog.Name) {throw "Неизвестный пакет: $name"}}
if (@($OfflineFolder,$BundleFolder,$ExportRelease | Where-Object {$_}).Count -gt 1) {throw 'Выберите один режим работы с комплектом'}
if ($OfflineFolder -and $Release) {throw 'В офлайн-режиме ссылка на релиз не используется'}
$runtime = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'runtime.json') -Raw | ConvertFrom-Json).python
& (Join-Path $PSScriptRoot 'Migrate-InstallationData.ps1')
$cache = Join-Path $root 'data/.cache'
$bootstrap = Join-Path $cache ('installer-python-' + $runtime.sha256.Substring(0,12))
$python = Join-Path $bootstrap 'python.exe'
if (!(Test-Path -LiteralPath $python)) {
    [IO.Directory]::CreateDirectory($cache) | Out-Null
    if ($OfflineFolder) { $archive = Join-Path $OfflineFolder ('runtime\'+$runtime.name) }
    else {
        $archive = Join-Path $cache $runtime.name
        if (!(Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $runtime.sha256) {
            $part = $archive + '.part'
            & curl.exe -fsSL --retry 4 -o $part $runtime.url
            if ($LASTEXITCODE -ne 0) {throw 'Не удалось скачать загрузчик Python'}
            if ((Get-FileHash -LiteralPath $part).Hash -ne $runtime.sha256) {throw 'Неверная SHA-256 загрузчика'}
            Move-Item -LiteralPath $part -Destination $archive -Force
        }
    }
    if (!(Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $runtime.sha256) {throw "Отсутствует или повреждён $archive"}
    $stage = Join-Path $cache ('bootstrap-' + [guid]::NewGuid().ToString('N'))
    Expand-Archive -LiteralPath $archive -DestinationPath $stage
    [IO.Directory]::Move($stage,$bootstrap)
}
$arguments = @((Join-Path $PSScriptRoot 'install.py'),'--cuda',$Cuda)
if ($AppOnly) { $arguments += '--app-only' } else { $arguments += @('--models') + @($selected) }
foreach ($pair in @(@('--offline',$OfflineFolder),@('--bundle',$BundleFolder),@('--export-release',$ExportRelease),@('--sdxl',$SdxlModels))) {
    if ($pair[1]) {$arguments += @($pair[0],$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($pair[1]))}
}
if ($Release) {$arguments += @('--release',$Release.TrimEnd('/'))}
if ($LamaCuda) {$arguments += '--lama-cuda'}
& $python -B -X utf8 @arguments
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
Write-Host 'Готово.'
