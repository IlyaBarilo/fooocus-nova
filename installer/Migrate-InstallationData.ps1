$ErrorActionPreference = 'Stop'
$root = (Get-Item -LiteralPath (Split-Path -Parent $PSScriptRoot)).FullName
if ((Test-Path -LiteralPath (Join-Path $root '.git')) -or
    !(Test-Path -LiteralPath (Join-Path $root 'app/classic/build_info.json') -PathType Leaf)) { return }

$data = Join-Path $root 'data'
$updates = Join-Path $root 'updates'
$marker = Join-Path $data '.installation-layout-v2'
if (Test-Path -LiteralPath $marker) { return }

# Read the layout of older Windows releases only. Repository development files are outside this migration.
$legacy = Join-Path $root 'local'
$directories = [ordered]@{
    '.cache' = (Join-Path $data '.cache')
    'models' = (Join-Path $data 'models')
    'outputs' = (Join-Path $data 'outputs')
    'runtime' = (Join-Path $data 'runtime')
    'updates' = $updates
}

function Assert-InstallationPath([string] $path) {
    $resolved = [IO.Path]::GetFullPath($path)
    if (!$resolved.StartsWith($root + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the installation: $path"
    }
    for ($entry = $resolved; $entry.Length -gt $root.Length; $entry = Split-Path -Parent $entry) {
        $item = Get-Item -LiteralPath $entry -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Data migration requires a regular directory: $entry"
        }
    }
}

Assert-InstallationPath $data
Assert-InstallationPath $updates
$moves = foreach ($directory in $directories.Keys) {
    $source = Join-Path $legacy $directory
    if (!(Test-Path -LiteralPath $source -PathType Container)) { continue }
    $target = $directories[$directory]
    Assert-InstallationPath $source
    Assert-InstallationPath $target
    if (Test-Path -LiteralPath $target) {
        throw "Data migration found an existing destination. Both directories were kept: $target"
    }
    [PSCustomObject]@{ Source = $source; Target = $target }
}

[IO.Directory]::CreateDirectory($data) | Out-Null
foreach ($move in $moves) {
    [IO.Directory]::Move($move.Source, $move.Target)
}
[IO.Directory]::CreateDirectory($updates) | Out-Null
[IO.File]::WriteAllText($marker, '2')
