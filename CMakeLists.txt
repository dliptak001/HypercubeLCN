cmake_minimum_required(VERSION 3.20)
project(HypercubeLCN VERSION 2.0.0)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Family convention (matches HypercubeCascade): fast-math in Release,
# everywhere — the exes and the Python wheel compile the same way.
# HYPERCUBE_ARCH controls -march (same knob as python/CMakeLists.txt).
# "native" tunes for the machine that builds, and is the default when this
# repository is built on its own. Inside another project the default is
# portable, because that program may be run elsewhere: "x86-64-v2" on
# x86-64, and "none", which skips -march, on anything else.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_HLCN_ARCH "native")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
       AND NOT CMAKE_OSX_ARCHITECTURES)
    set(_HLCN_ARCH "x86-64-v2")
else()
    set(_HLCN_ARCH "none")
endif()
set(HYPERCUBE_ARCH "${_HLCN_ARCH}" CACHE STRING
    "Target architecture for -march (native, x86-64-v2, none)")

if(MSVC)
    # MSVC spells the same choices its own way and has no -march.
    add_compile_options("$<$<CONFIG:Release>:/O2;/fp:fast>")
else()
    add_compile_options("$<$<CONFIG:Release>:-O3;-ffast-math>")
    # Clang reads -ffast-math as a promise that no value is ever infinite
    # or NaN, and drops the code that depends on one: the infinity
    # Training holds before any best epoch, and the bit tests that reject
    # non-finite values. This keeps them working. GCC builds are not
    # changed.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_compile_options("$<$<CONFIG:Release>:-fno-finite-math-only>")
    endif()
    if(NOT HYPERCUBE_ARCH STREQUAL "none")
        if(HYPERCUBE_ARCH STREQUAL "native")
            add_compile_options(
                "$<$<CONFIG:Release>:-march=native;-mtune=native>")
        else()
            add_compile_options(
                "$<$<CONFIG:Release>:-march=${HYPERCUBE_ARCH};-mtune=generic>")
        endif()
    endif()
endif()

# SDK surface: Core and Training, nothing else. The Python wheel
# compiles these sources itself (PIC); keep python/CMakeLists.txt
# CORE_SOURCES in step with this list, and the sdist.force-include list
# in python/pyproject.toml, which puts them in the Python source package.
# That list also names every header these sources include (Rng.h is one).
find_package(Threads REQUIRED)
add_library(HypercubeLCNCore STATIC
        Core.cpp
        Training.cpp
        Workers.cpp)
target_link_libraries(HypercubeLCNCore PUBLIC Threads::Threads)
# Core.h needs C++20 or later: whatever links the library is compiled as
# C++23 too.
target_compile_features(HypercubeLCNCore PUBLIC cxx_std_23)
target_include_directories(HypercubeLCNCore PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR})

# The examples and tests are for this repository built on its own. Another
# project that adds this folder gets the library and nothing else.
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    return()
endif()

# examples/common/Embedding is an example helper (grid order <-> vertex
# order), not SDK surface: each target that uses it compiles it in.
add_executable(lcn_raman
        examples/RamanBaseline/lcn_raman.cpp
        examples/RamanBaseline/BaselineExtractor.cpp
        examples/RamanBaseline/RamanDataset.cpp
        examples/common/Embedding.cpp)
target_link_libraries(lcn_raman PRIVATE HypercubeLCNCore)
target_include_directories(lcn_raman PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaseline)

add_executable(lcn_raman_extract
        examples/RamanBaseline/lcn_raman_extract.cpp
        examples/RamanBaseline/BaselineExtractor.cpp
        examples/RamanBaseline/RamanDataset.cpp
        examples/RamanBaseline/RamanExtract.cpp
        examples/common/Embedding.cpp)
target_link_libraries(lcn_raman_extract PRIVATE HypercubeLCNCore)
target_include_directories(lcn_raman_extract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaseline)

add_executable(lcn_raman_narrow
        examples/RamanBaselineNarrowIO/lcn_raman_narrow.cpp
        examples/RamanBaseline/BaselineExtractor.cpp
        examples/RamanBaseline/RamanDataset.cpp
        examples/common/Embedding.cpp)
target_link_libraries(lcn_raman_narrow PRIVATE HypercubeLCNCore)
target_include_directories(lcn_raman_narrow PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaseline
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaselineNarrowIO)

add_executable(lcn_raman_narrow_extract
        examples/RamanBaselineNarrowIO/lcn_raman_narrow_extract.cpp
        examples/RamanBaseline/BaselineExtractor.cpp
        examples/RamanBaseline/RamanDataset.cpp
        examples/RamanBaseline/RamanExtract.cpp
        examples/common/Embedding.cpp)
target_link_libraries(lcn_raman_narrow_extract PRIVATE HypercubeLCNCore)
target_include_directories(lcn_raman_narrow_extract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaseline
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/RamanBaselineNarrowIO)

add_executable(lcn_mnist
        examples/mnist/lcn_mnist.cpp
        examples/common/SpatialAug.cpp
        examples/common/SpatialEmbed.cpp)
target_link_libraries(lcn_mnist PRIVATE HypercubeLCNCore)
target_include_directories(lcn_mnist PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/mnist)

add_executable(lcn_dct examples/dct/lcn_dct.cpp)
target_link_libraries(lcn_dct PRIVATE HypercubeLCNCore)
target_include_directories(lcn_dct PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common)

enable_testing()

# The API contract of Core and Training, one printed line per check.
add_executable(lcn_smoketest tests/smoketest.cpp)
target_link_libraries(lcn_smoketest PRIVATE HypercubeLCNCore)
add_test(NAME smoketest COMMAND lcn_smoketest)

add_executable(lcn_test_embedding
        tests/test_embedding.cpp
        examples/common/Embedding.cpp)
target_include_directories(lcn_test_embedding PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/common)
add_test(NAME embedding COMMAND lcn_test_embedding)
