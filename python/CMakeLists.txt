cmake_minimum_required(VERSION 3.20)
project(HypercubeLCNPython LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── pybind11 ──
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# ── Optimization flags (match main project / sibling python builds) ──
# HYPERCUBE_ARCH controls -march. Defaults to "native" for local dev builds.
# cibuildwheel overrides to "x86-64-v2" (x86_64) or "none" (ARM, MSVC).
set(HYPERCUBE_ARCH "native" CACHE STRING "Target architecture for -march (native, x86-64-v2, none)")

if(MSVC)
    add_compile_options(/O2 /fp:fast)
else()
    add_compile_options(-O3 -ffast-math)
    # Clang reads -ffast-math as a promise that no value is ever infinite
    # or NaN, and drops the code that depends on one: the infinity Training
    # holds before any best epoch, and the bit tests that reject non-finite
    # values. This keeps them working. GCC builds are not changed.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_compile_options(-fno-finite-math-only)
    endif()
    if(NOT HYPERCUBE_ARCH STREQUAL "none")
        if(HYPERCUBE_ARCH STREQUAL "native")
            add_compile_options(-march=native -mtune=native)
        else()
            add_compile_options(-march=${HYPERCUBE_ARCH} -mtune=generic)
        endif()
    endif()
    add_compile_options(-Wall -Wextra -Wno-unknown-pragmas)
endif()

# ── Core sources compiled directly into the module (PIC required) ──
# In a clone of the repository they sit at its root, one level up. In the
# source package from PyPI they sit in core/, where pyproject.toml
# (sdist.force-include) puts a copy. The repository is tried first.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Core.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Training.cpp")
    set(CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/Core.cpp")
    set(CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/core")
else()
    message(FATAL_ERROR
        "Core.cpp and Training.cpp were not found, in ../ or in core/. "
        "Build from a clone of https://github.com/dliptak001/HypercubeLCN "
        "(pip install ./python), or from the hypercube-lcn source package "
        "on PyPI.")
endif()
message(STATUS "hypercube_lcn core sources: ${CORE_DIR}")
set(CORE_SOURCES
    ${CORE_DIR}/Core.cpp
    ${CORE_DIR}/Training.cpp
    ${CORE_DIR}/Workers.cpp
)

# ── Package version (single source: hypercube_lcn/_version.py) ──
set(_HLCN_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/hypercube_lcn/_version.py")
set(HYPERCUBE_LCN_VERSION "")
file(STRINGS "${_HLCN_VERSION_FILE}" _HLCN_VERSION_LINES)
foreach(_line IN LISTS _HLCN_VERSION_LINES)
    # Strip CR (Windows) and match: __version__ = "x.y.z"
    string(REPLACE "\r" "" _line "${_line}")
    if(_line MATCHES "^__version__[ \t]*=[ \t]*\"([^\"]+)\"")
        set(HYPERCUBE_LCN_VERSION "${CMAKE_MATCH_1}")
        break()
    endif()
endforeach()
if(HYPERCUBE_LCN_VERSION STREQUAL "")
    message(FATAL_ERROR
        "Could not parse __version__ from hypercube_lcn/_version.py")
endif()
message(STATUS "hypercube_lcn version: ${HYPERCUBE_LCN_VERSION}")

# ── Build the Python extension module ──
pybind11_add_module(_core bindings.cpp ${CORE_SOURCES})
target_include_directories(_core PRIVATE ${CORE_DIR})
target_link_libraries(_core PRIVATE Threads::Threads)
target_compile_definitions(_core PRIVATE
    "HYPERCUBE_LCN_VERSION=\"${HYPERCUBE_LCN_VERSION}\"")

# ── Linking ──
if(MINGW)
    # Static libgcc/libstdc++ keep the .pyd free of those DLLs. Do NOT static-link
    # winpthread: mingw-w64 15.2.0's libwinpthread.a references __intrinsic_setjmpex
    # and fails at link (same constraint as the sibling python builds).
    # Posix-model MinGW still needs libwinpthread-1.dll at runtime — ship the DLL
    # from THIS toolchain (stale copies miss symbols like nanosleep64).
    target_link_options(_core PRIVATE -static-libgcc -static-libstdc++)
    find_file(WINPTHREAD_DLL libwinpthread-1.dll PATHS ENV PATH NO_DEFAULT_PATH)
    if(WINPTHREAD_DLL)
        install(FILES ${WINPTHREAD_DLL} DESTINATION hypercube_lcn)
    endif()
endif()

# ── Install into the hypercube_lcn package directory ──
install(TARGETS _core DESTINATION hypercube_lcn)
