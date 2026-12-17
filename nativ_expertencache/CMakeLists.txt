cmake_minimum_required(VERSION 3.20)
# Expertencache-Simulator als eigene Bibliothek, getrennt vom Inferenz-Host.
# Windows uds7_expertencache.dll, Linux libuds7_expertencache.so aus demselben Stand. Eigener Quelltext, keine fremden Kopfdateien.
#   cmake -S nativ_expertencache -B <bau> -DCMAKE_BUILD_TYPE=Release && cmake --build <bau>
# Python-Referenz und Lader: referenz/uds7modell/expertencache.py (nativ_bibliothek; Umgebung UDS7_EXPERTENCACHE_LIB).
project(uds7_expertencache LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

add_library(uds7_expertencache SHARED uds7_expertencache.cpp)
if(MSVC)
    target_compile_options(uds7_expertencache PRIVATE /W3 /utf-8)
    set_target_properties(uds7_expertencache PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
    target_compile_options(uds7_expertencache PRIVATE -Wall -Wextra)
    set_target_properties(uds7_expertencache PROPERTIES PREFIX "lib")
endif()
