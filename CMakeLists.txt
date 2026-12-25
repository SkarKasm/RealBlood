cmake_minimum_required(VERSION 3.21)
project(RealBlood VERSION 0.9.30 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

# CommonLibSSE-NG, vendored (SE + AE, no VR, no tests)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ENABLE_SKYRIM_VR OFF CACHE BOOL "" FORCE)
set(ENABLE_SKYRIM_SE ON CACHE BOOL "" FORCE)
set(ENABLE_SKYRIM_AE ON CACHE BOOL "" FORCE)
add_subdirectory(extern/CommonLibSSE-NG EXCLUDE_FROM_ALL)

add_library(RealBlood SHARED src/main.cpp src/Bodies.cpp src/BodyRuns.cpp src/WoundShader.cpp src/CutDraw.cpp src/Gore.cpp src/gore/gorecore.cpp)
target_link_libraries(RealBlood PRIVATE CommonLibSSE::CommonLibSSE)
target_compile_options(RealBlood PRIVATE /utf-8 /EHsc /permissive- /Zc:preprocessor)
target_precompile_headers(RealBlood PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/extern/CommonLibSSE-NG/include/SKSE/Impl/PCH.h")
target_compile_options(CommonLibSSE PRIVATE /utf-8 /Zc:preprocessor)

# keep build-machine paths out of the release DLL (log source locations, PDB path)
string(REPLACE "/" "\\" RB_TRIM "${CMAKE_SOURCE_DIR}/")
target_compile_options(RealBlood PRIVATE "/d1trimfile:${RB_TRIM}")
target_compile_options(CommonLibSSE PRIVATE "/d1trimfile:${RB_TRIM}")
target_link_options(RealBlood PRIVATE "/PDBALTPATH:%_PDB%")

# offline voxel gore tool (milestone 1 of docs/VOXEL_GORE_SKYRIM_PLAN.md); no game code
add_executable(gore_offline tools/gore_offline/gore_offline.cpp src/gore/gorecore.cpp)
target_compile_options(gore_offline PRIVATE /utf-8 /EHsc /permissive- /fp:precise /O2)
