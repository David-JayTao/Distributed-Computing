$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskPython = Join-Path $taskRoot 'Exp2-Pruning\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw '找不到本机虚拟环境，请先按中文运行说明配置。' }
$env:PYTHONIOENCODING = 'utf-8'
& $taskPython (Join-Path $taskRoot 'tools\run_chinese_notebooks.py')
if ($LASTEXITCODE -ne 0) { throw 'Notebook 运行未完成，请查看 results/chinese_execution.log。' }
& $taskPython (Join-Path $taskRoot 'tools\finalize_chinese_delivery.py')
if ($LASTEXITCODE -ne 0) { throw '报告或提交包生成失败，请检查终端信息。' }
Write-Host '实验二、三中文版均已运行完成，所有输出已保存。'
