# Builds build\train_transforms.exe with CLion's g++ and lcn_raman's release
# flags. It does not touch the cmake-build-* folders.
$here = $PSScriptRoot
$root = Split-Path $here
$env:PATH = "C:\Program Files\JetBrains\CLion 2026.3.1\bin\mingw\bin;" + $env:PATH
New-Item -ItemType Directory -Force "$here\build" | Out-Null
& g++ -O3 -DNDEBUG -std=gnu++23 -ffast-math -march=native -mtune=native -Wall -Wextra "-I$root" "-I$root\examples\common" "$here\train_transforms.cpp" "$root\Core.cpp" "$root\Training.cpp" -o "$here\build\train_transforms.exe"
exit $LASTEXITCODE
