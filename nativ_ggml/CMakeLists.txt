cmake_minimum_required(VERSION 3.20)
# nativer Host uds7_ggml (Windows-DLL und Linux-SO aus demselben Stand). Er bindet llama.cpp/ggml (MIT, extern,
# github.com/ggml-org/llama.cpp) zur Laufzeit aus einem Ordner, den der Aufrufer nennt, und die UDiSCo-Bibliothek ebenso; beim Bau
# braucht er nur die Kopfdateien derselben llama.cpp-Fassung:
#   cmake -S nativ_ggml -B <bau> -DLLAMA_CPP_QUELLE=<llama.cpp-Quellordner
# Kein fremder Quelltext wird übersetzt oder eingebunden außer den Kopfdateien (include/llama.h, ggml/include/*.h).
project(uds7_ggml LANGUAGES CXX)

set(LLAMA_CPP_QUELLE "" CACHE PATH "Quellordner von llama.cpp (nur Kopfdateien werden benutzt)")
if(NOT EXISTS "${LLAMA_CPP_QUELLE}/include/llama.h")
    message(FATAL_ERROR "LLAMA_CPP_QUELLE: ${LLAMA_CPP_QUELLE}/include/llama.h fehlt")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

add_library(uds7_ggml SHARED uds7_ggml.cpp uds7_medien.cpp uds7_medien_graphen.cpp)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_target(check_b13146_nativ_ggml
    COMMAND "${Python3_EXECUTABLE}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/bau.py" "${LLAMA_CPP_QUELLE}" --check
    VERBATIM)
add_dependencies(uds7_ggml check_b13146_nativ_ggml)
target_include_directories(uds7_ggml PRIVATE "${LLAMA_CPP_QUELLE}/include" "${LLAMA_CPP_QUELLE}/ggml/include")
# LLAMA_SHARED/GGML_SHARED ohne _BUILD: die Kopfdateien deklarieren dllimport; der Host benutzt aber nur Typen und decltype,
# alle Funktionen kommen über GetProcAddress/dlsym.
target_compile_definitions(uds7_ggml PRIVATE LLAMA_SHARED GGML_SHARED)
if(MSVC)
    target_compile_options(uds7_ggml PRIVATE /W3 /utf-8 /wd4996)
    set_target_properties(uds7_ggml PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
    target_compile_options(uds7_ggml PRIVATE -Wall -Wextra -Wno-deprecated-declarations)
    target_link_libraries(uds7_ggml PRIVATE ${CMAKE_DL_LIBS} pthread)
    set_target_properties(uds7_ggml PROPERTIES PREFIX "lib")
endif()

# MTP-Spekulation (uds7_spec): bindet beim Laden llama-common und llama derselben Fassung (common_speculative, draft-mtp). Nur mit
#   -DLLAMA_CPP_BAU=<Bauordner von llama.cpp mit LLAMA_BUILD_COMMON=ON> ; Laufzeit-CRT dynamisch wie llama-common (Windows /MD).
set(LLAMA_CPP_BAU "" CACHE PATH "Bauordner von llama.cpp (llama-common, llama, ggml-base) für uds7_spec; leer = nicht bauen")
if(LLAMA_CPP_BAU)
    add_library(uds7_spec SHARED uds7_spec.cpp)
    add_dependencies(uds7_spec check_b13146_nativ_ggml)
    target_include_directories(uds7_spec PRIVATE "${LLAMA_CPP_QUELLE}/common" "${LLAMA_CPP_QUELLE}/vendor" "${LLAMA_CPP_QUELLE}/include"
                               "${LLAMA_CPP_QUELLE}/ggml/include")
    target_compile_definitions(uds7_spec PRIVATE LLAMA_SHARED GGML_SHARED)
    if(WIN32)
        target_link_libraries(uds7_spec PRIVATE "${LLAMA_CPP_BAU}/common/llama-common.lib" "${LLAMA_CPP_BAU}/src/llama.lib"
                              "${LLAMA_CPP_BAU}/ggml/src/ggml-base.lib")
        set_target_properties(uds7_spec PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    else()
        target_link_directories(uds7_spec PRIVATE "${LLAMA_CPP_BAU}/bin")
        target_link_libraries(uds7_spec PRIVATE llama-common llama ggml-base)
        set_target_properties(uds7_spec PROPERTIES PREFIX "lib")
    endif()
endif()
