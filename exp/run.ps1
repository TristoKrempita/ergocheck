param([string]$script)
$env:PYTHONPATH = "C:\Users\Tristan\projects\formcheck-i4b\src"
$env:PYTHONIOENCODING = "utf-8"
$py = "C:\Users\Tristan\projects\formcheck\.venv\Scripts\python.exe"
Set-Location C:\Users\Tristan\projects\formcheck-i4b\exp
& $py $script @args
