cmake_minimum_required(VERSION 3.20)
project(dbscan_fast LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(dbscan_fast src/main.cpp)
target_include_directories(dbscan_fast PRIVATE include)

if(MSVC)
    target_compile_options(dbscan_fast PRIVATE
        /W4
        /O2
        /arch:AVX2
        /fp:fast
        /utf-8
        /wd4100
    )
endif()
