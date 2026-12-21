set(CMAKE_CXX_STANDARD 17)

if(DEFINED MPI)
    add_definitions("-DRICH_MPI")
    add_definitions("-D__WITH_MPI")
    add_definitions("-DSTORM_WITH_MPI")
    add_definitions("-DMADVORO_WITH_MPI")
    add_definitions("-DSPATIAL_DS_WITH_MPI")
    message(STATUS "Defined 'RICH_MPI', '__WITH_MPI', 'STORM_WITH_MPI', 'MADVORO_WITH_MPI', and 'SPATIAL_DS_WITH_MPI'")
endif()

set(CMAKE_CXX_FLAGS "")
set(CMAKE_Fortran_FLAGS "")

set(CXX_WARNING_FLAGS "")
list(APPEND CXX_WARNING_FLAGS
    "-Wextra"
    "-Wshadow"
    "-Wunused-value"
    "-Wunused-variable"
    "-Wunused-function"
    "-Wunused-macros"
    "-Werror=return-type")

list(APPEND CMAKE_CXX_FLAGS ${CXX_WARNING_FLAGS})
list(APPEND CMAKE_CXX_FLAGS
    "-fno-common")

# energy groups
if(NOT DEFINED ENERGY_GROUPS_NUM)
    set(ENERGY_GROUPS_NUM 1)
endif()

add_definitions("-DENERGY_GROUPS_NUM=${ENERGY_GROUPS_NUM}")

if(DEFINED MAX_TRACERS)
    add_definitions("-DMAX_TRACERS=${MAX_TRACERS}")
    message(STATUS "Configured MAX_TRACERS=${MAX_TRACERS}")
endif()

if(DEFINED HIGH_RES)
    message(STATUS "High-resolution mode enabled")
    add_definitions("-DHIGH_RES")
endif()

if(DEFINED ASAN)
    message(STATUS "Address Sanitizer Enabled")
    list(APPEND CMAKE_CXX_FLAGS "-fsanitize=address,undefined,bounds" "-fno-omit-frame-pointer" "-g1")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address,undefined,bounds")
    if(NOT DEFINED GNU)
        list(APPEND CMAKE_CXX_FLAGS "-shared-libasan")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -shared-libasan")
    endif()
endif()

if(DEFINED MC_DEBUG)
    # status message
    message(STATUS "Monte Carlo Debug Mode Enabled")
    add_definitions("-DSTORM_DEBUG")
    message(STATUS "Defined 'STORM_DEBUG'")
endif()

if(DEFINED MC_TRACE_DEBUG)
    message(STATUS "Monte Carlo Trace Debug Enabled with history size ${MC_TRACE_DEBUG}")
    add_definitions("-DSTORM_WITH_TRACING_HISTORY=${MC_TRACE_DEBUG}")
endif()

if(DEFINED MEMORY_DEBUG)
    message(STATUS "Memory Debug Mode Enabled")
    add_definitions("-DMEMORY_DEBUG")
endif()

if(DEFINED TIMING)
    message(STATUS "Timing Mode Enabled")
    add_definitions("-DTIMING")
endif()

if(DEFINED MEMORY_PROFILE)
    message(STATUS "Memory Profile Mode Enabled")
    add_definitions("-DMEMORY_PROFILE")
endif()

# if build is Debug
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_definitions("-DDEBUG")
    message(STATUS "Build Type: Debug")
else()
    if(NOT DEFINED FORCE_ASSERT)
        add_definitions("-DNDEBUG")
    else()
        message(STATUS "Assertions forced on (FORCE_ASSERT)")
    endif()
    add_definitions("-DOMPI_SKIP_MPICXX")
endif()

set(RICH_CXX_OPTIMIZATION "-O2" CACHE STRING
    "C++ optimization level for non-debug RICH targets (-O2 or -O3)")
set_property(CACHE RICH_CXX_OPTIMIZATION PROPERTY STRINGS "-O2" "-O3")
if(NOT RICH_CXX_OPTIMIZATION STREQUAL "-O2" AND
   NOT RICH_CXX_OPTIMIZATION STREQUAL "-O3")
    message(FATAL_ERROR
        "RICH_CXX_OPTIMIZATION must be -O2 or -O3; fast-math modes are unsupported")
endif()
list(APPEND CMAKE_CXX_FLAGS_RELEASE "${RICH_CXX_OPTIMIZATION}")
list(APPEND CMAKE_CXX_FLAGS_DEBUG
        "-O0"
        "-g3"
        "-gdwarf-3"
        "-fno-omit-frame-pointer"
        "-fno-optimize-sibling-calls"
        "-fstack-protector-all"
        "-D_GLIBCXX_ASSERTIONS" # "-D_GLIBCXX_DEBUG"
        "-DDEBUG")

if(DEFINED GNU)
    list(APPEND CMAKE_CXX_FLAGS
            "-static-libgcc"
            "-static-libstdc++"
            "-Wdouble-promotion"
            "-rdynamic"
            "-fstrict-aliasing"
            "-Wno-deprecated-copy"
            "-Wno-double-promotion"
            "-Wno-shadow"
            # GCC fuses a*b+c into FMA by default where the ISA has it (always on aarch64),
            # which breaks the exact-arithmetic Delaunay predicates in MadVoro
            "-ffp-contract=off"
            # sqrt and the like do not set errno (nothing reads it), so loops with them can vectorize
            "-fno-math-errno")

    list(APPEND CMAKE_Fortran_FLAGS
            "-fall-intrinsics"
            "-std=f2018"
            "-fdec-static"
            "-finit-local-zero"
            "-finit-integer=-2147483647"
            "-finit-real=snan"
            "-finit-logical=True"
            "-finit-derived"
            "-ffpe-trap=invalid,zero,overflow"
            "-ffree-line-length-none"
            "-cpp"
            "-fdefault-real-8"
            "-fdefault-double-8"
            "-fbacktrace"
            "-g"
            "-Wall"
            "-Wextra"
            "-Wsurprising"
            "-Wpedantic"
            "-Wno-uninitialized")

    # -mcmodel=medium exists only on x86-64; gfortran on aarch64 rejects it.
    # compiler_flags.cmake runs before project(), when CMAKE_SYSTEM_PROCESSOR and
    # CMAKE_HOST_SYSTEM_PROCESSOR are still empty, so fall back to OS_PLATFORM.
    set(_rich_host_arch "${CMAKE_SYSTEM_PROCESSOR}")
    if(NOT _rich_host_arch)
        set(_rich_host_arch "${CMAKE_HOST_SYSTEM_PROCESSOR}")
    endif()
    if(NOT _rich_host_arch)
        cmake_host_system_information(RESULT _rich_host_arch QUERY OS_PLATFORM)
    endif()
    if(_rich_host_arch MATCHES "x86_64|AMD64")
        list(APPEND CMAKE_Fortran_FLAGS "-mcmodel=medium")
    endif()

    list(APPEND CMAKE_Fortran_FLAGS_DEBUG
            "-O0"
            "-fcheck=all"
            "-Wno-maybe-uninitialized"
            "-Wno-tabs"
            "-Wno-conversion")
    list(APPEND CMAKE_Fortran_FLAGS_RELEASE "-O2")
endif()

if(DEFINED INTEL)
    list(APPEND CMAKE_Fortran_FLAGS
            "-init=arrays,zero,minus_huge,snan"
            "-fp-speculation=safe"
            "-r8"
            "-assume no2underscores"
            "-lstdc++"
            "-lrt"
            "-traceback"
            "-fpe0"
            "-gen-interfaces"
            "-warn all"
            "-warn errors"
            "-mcmodel=medium")

    list(APPEND CMAKE_Fortran_FLAGS_DEBUG
            "-O0"
            "-fp-model precise"
            "-fp-model source"
            "-fimf-arch-consistency=true"
            "-fp-stack-check"
            "-debug"
            "-check bounds"
            "-check format"
            "-check output_conversion"
            "-check pointers"
            "-check uninit"
            "-check stack"
            "-check shape"
            "-mcmodel=medium"
            "-shared-intel")
        
        list(APPEND CMAKE_Fortran_FLAGS_RELEASE "-O2")

        list(APPEND CMAKE_CXX_FLAGS
                "-fp-model precise"
                "-fp-speculation=safe" # no speculative FP ops: drivers enable FP traps (feenableexcept)
                "-diag-remark=13397,13401,15552,2196"
                "-Wall"
                "-qopenmp"
                "-ansi-alias"
                "-fimf-arch-consistency=true")

        list(APPEND CMAKE_CXX_FLAGS_DEBUG
                "-diag-disable=openmp"
                "-Wno-unknown-pragmas")
        
        if(NOT DEFINED RICH_INTEL_ARCH_FLAG)
                set(_rich_intel_arch "${CMAKE_SYSTEM_PROCESSOR}")
                if(NOT _rich_intel_arch)
                        set(_rich_intel_arch "${CMAKE_HOST_SYSTEM_PROCESSOR}")
                endif()
                if(NOT _rich_intel_arch)
                        cmake_host_system_information(RESULT _rich_intel_arch QUERY OS_PLATFORM)
                endif()
                if(_rich_intel_arch MATCHES "x86_64|AMD64")
                        set(RICH_INTEL_ARCH_FLAG "-march=core-avx2" CACHE STRING
                                "Optional architecture flag for Intel Release builds (empty to disable)")
                else()
                        set(RICH_INTEL_ARCH_FLAG "" CACHE STRING
                                "Optional architecture flag for Intel Release builds (empty to disable)")
                endif()
        endif()
        if(RICH_INTEL_ARCH_FLAG)
                list(APPEND CMAKE_CXX_FLAGS_RELEASE "${RICH_INTEL_ARCH_FLAG}")
        endif()
        list(APPEND CMAKE_CXX_FLAGS_RELEASE "-qopenmp")
endif()

list(JOIN CMAKE_CXX_FLAGS_RELEASE " " CMAKE_CXX_FLAGS_RELEASE)
list(JOIN CMAKE_CXX_FLAGS_DEBUG " " CMAKE_CXX_FLAGS_DEBUG)
list(JOIN CMAKE_CXX_FLAGS " " CMAKE_CXX_FLAGS)
list(JOIN CMAKE_Fortran_FLAGS_RELEASE " " CMAKE_Fortran_FLAGS_RELEASE)
list(JOIN CMAKE_Fortran_FLAGS_DEBUG " " CMAKE_Fortran_FLAGS_DEBUG)
list(JOIN CMAKE_Fortran_FLAGS " " CMAKE_Fortran_FLAGS)
