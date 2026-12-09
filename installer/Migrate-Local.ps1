$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath (Split-Path -Parent $PSScriptRoot)).FullName
$local = Join-Path $root 'local'
$moves = [ordered]@{
    '.cache' = '.cache'
    'models' = 'models'
    'outputs' = 'outputs'
    'runtime' = 'runtime'
    'dist' = 'dist'
    'history' = 'history'
    'downloads' = 'downloads'
    'build' = 'build'
    '.venv' = 'environments/dot-venv'
    'venv' = 'environments/venv'
    'python_embeded' = 'environments/python_embeded'
    'python_embedded' = 'environments/python_embedded'
    '.pytest_cache' = 'cache-pytest'
}

$privateFiles = Get-ChildItem -LiteralPath $root -File -Force |
    Where-Object { $_.Extension -in '.docx', '.pem', '.key' -or
                   ($_.Name -like '.env*' -and $_.Name -ne '.env.example') }
foreach ($file in $privateFiles) {
    $moves[$file.Name] = 'private/' + $file.Name
}

# Leave repository metadata, source files, and the standalone offline-kit format in place.
foreach ($directory in @('app', 'classic', 'devtools', 'flux', 'installer', 'qwen', 'tests')) {
    $folder = Join-Path $root $directory
    if (!(Test-Path -LiteralPath $folder -PathType Container)) { continue }
    foreach ($cache in Get-ChildItem -LiteralPath $folder -Directory -Recurse -Filter '__pycache__') {
        $relative = $cache.FullName.Substring($root.Length + 1)
        $moves[$relative] = 'pycache-legacy/' + $relative
    }
}

function Assert-PlainPath([string] $path, [string] $base) {
    $fullPath = [IO.Path]::GetFullPath($path)
    if (!$fullPath.StartsWith($base + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the expected directory: $path"
    }
    for ($entry = $fullPath; $entry.Length -gt $base.Length; $entry = Split-Path -Parent $entry) {
        $item = Get-Item -LiteralPath $entry -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "A link or junction needs manual migration: $entry"
        }
    }
}

Assert-PlainPath $local $root
$pending = foreach ($name in $moves.Keys) {
    $source = Join-Path $root $name
    if (!(Test-Path -LiteralPath $source)) { continue }
    $target = Join-Path $local $moves[$name]
    Assert-PlainPath $source $root
    Assert-PlainPath $target $local
    if (Test-Path -LiteralPath $target) {
        throw "Destination already exists: $target. Both locations were kept."
    }
    [PSCustomObject]@{
        Source = $source
        Target = $target
        IsDirectory = (Test-Path -LiteralPath $source -PathType Container)
    }
}

foreach ($move in $pending) {
    [IO.Directory]::CreateDirectory((Split-Path -Parent $move.Target)) | Out-Null
    if ($move.IsDirectory) { [IO.Directory]::Move($move.Source, $move.Target) }
    else { [IO.File]::Move($move.Source, $move.Target) }
    Write-Output "Moved to $($move.Target.Substring($root.Length + 1))"
}
