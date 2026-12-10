[CmdletBinding()]
param(
    [Parameter(Position=0)][ValidateSet('setup')][string]$Command = 'setup',
    [string[]]$Models, [switch]$All, [switch]$AppOnly, [string]$OfflineFolder, [string]$Release,
    [string]$BundleFolder, [string]$ExportRelease, [string]$SdxlModels, [switch]$LamaCuda,
    [ValidateSet('auto','cu118','cu128')][string]$Cuda = 'auto'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$catalog = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'catalog.json') -Raw -Encoding UTF8 | ConvertFrom-Json).PSObject.Properties
if ($OfflineFolder -and -not ($Models -or $All -or $AppOnly)) {
    $selectionFile = Join-Path $OfflineFolder 'selection.json'
    if (Test-Path -LiteralPath $selectionFile -PathType Leaf) {
        $Models = Get-Content -LiteralPath $selectionFile -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}
if ($AppOnly -and ($All -or $Models -or $BundleFolder -or $ExportRelease)) {throw 'Для -AppOnly не задавайте модели и выгрузку комплекта'}
if ($All -and $Models) {throw 'Выберите -All или -Models'}
$selected = if ($All) { @('all') } else { @($Models -split ',' | ForEach-Object {$_.Trim()} | Where-Object {$_}) }
if (-not $selected -and ($Models -or $BundleFolder -or $ExportRelease)) {throw 'Выберите модели через -Models или -All'}
foreach ($name in $selected) {if ($name -ne 'all' -and $name -notin $catalog.Name) {throw "Неизвестный пакет: $name"}}
if (@($OfflineFolder,$BundleFolder,$ExportRelease | Where-Object {$_}).Count -gt 1) {throw 'Выберите один режим работы с комплектом'}
if ($OfflineFolder -and $Release) {throw 'В офлайн-режиме ссылка на релиз не используется'}
if (-not $selected) { Write-Host 'Подготовка окружения Fooocus Nova...' }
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
if ($selected) { $arguments += @('--models') + @($selected) } else { $arguments += '--app-only' }
foreach ($pair in @(@('--offline',$OfflineFolder),@('--bundle',$BundleFolder),@('--export-release',$ExportRelease),@('--sdxl',$SdxlModels))) {
    if ($pair[1]) {$arguments += @($pair[0],$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($pair[1]))}
}
if ($Release) {$arguments += @('--release',$Release.TrimEnd('/'))}
if ($LamaCuda) {$arguments += '--lama-cuda'}
& $python -B -X utf8 @arguments
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
Write-Host 'Готово.'
