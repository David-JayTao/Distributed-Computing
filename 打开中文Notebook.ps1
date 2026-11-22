$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskWorkspace = Join-Path $taskRoot '分布式实验.code-workspace'
$taskLab2 = Join-Path $taskRoot 'Exp2-Pruning\09024211_刘酝潇_Lab2_中文版.ipynb'
$taskLab3 = Join-Path $taskRoot 'Exp3\09024211_刘酝潇_Lab3_中文版.ipynb'
& code --new-window $taskWorkspace $taskLab2 $taskLab3
