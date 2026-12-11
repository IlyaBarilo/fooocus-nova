$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $root

& .\Fooocus-Nova.bat setup
if ($LASTEXITCODE) { throw 'Windows runtime installation failed' }
if (!(Test-Path '.\data\.cache\windows\python_embeded\.runtime-ready' -PathType Leaf)) {
    throw 'Windows runtime is not ready'
}

$python = Join-Path $root 'data/.cache/windows/python_embeded/python.exe'
& $python -s -B -X utf8 -c "import sys, unittest; sys.path[:0]=['.', 'app/classic']; tests=unittest.defaultTestLoader.discover('tests'); sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())"
if ($LASTEXITCODE) { throw 'Automated tests failed' }

$log = Join-Path $root 'data/.cache/windows-smoke.log'
$errors = Join-Path $root 'data/.cache/windows-smoke-errors.log'
$port = 17865
$address = "http://127.0.0.1:$port/config"
$arguments = @('-s', '-B', '-u', '-X', 'utf8', 'installer/windows_launcher.py', '--no-open-browser', '--port', $port)
$application = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $errors
try {
    for ($attempt=0; $attempt -lt 60 -and !$application.HasExited; $attempt++) {
        try {
            $config = Invoke-RestMethod $address -TimeoutSec 2
            $components = $config.components.props.elem_id
            if ($config.title -like 'Fooocus Nova*' -and
                $components -contains 'model-download-refresh' -and
                $components -contains 'desktop-restart' -and
                ($components -like 'nova-session-*')) {
                Write-Output 'Fooocus Nova started with the new Windows runtime.'
                return
            }
        } catch { }
        Start-Sleep -Seconds 1
    }
    Get-Content -LiteralPath $log, $errors -Tail 30
    throw 'Windows startup smoke test failed'
} finally {
    if (!$application.HasExited) { Stop-Process -Id $application.Id }
}
