# run_tests.ps1 — build + run every Pedal-AI test. Usage:  .\run_tests.ps1   (optionally: .\run_tests.ps1 -N 1000000)
param([int]$N = 100000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force data, plots | Out-Null
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude -o pedal_tests.exe tests.cpp
foreach ($t in "scenarios","modes","attack","emergency") { .\pedal_tests.exe $t }
.\pedal_tests.exe property $N
