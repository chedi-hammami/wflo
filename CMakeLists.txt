cmake_minimum_required(VERSION 3.16)
project(wflo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(WFLO_NATIVE "Compile with -march=native (not portable across machines)" OFF)
option(WFLO_WERROR "Treat warnings as errors" OFF)
set(WFLO_SANITIZE "" CACHE STRING "Sanitizers, e.g. 'address,undefined' or 'thread'")

find_package(Threads REQUIRED)

add_executable(wflo src/main.cpp)
target_link_libraries(wflo PRIVATE Threads::Threads)
# -ffp-contract=off: no FMA fusion, so results are bit-identical across -march / compilers that honour it
target_compile_options(wflo PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -ffp-contract=off)
# Clang's -Wconversion also enables -Wsign-conversion (502 hits on the int/size_t index code);
# GCC does not enable it for C++.  The signed index arithmetic is deliberate and bounds-checked.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(wflo PRIVATE -Wno-sign-conversion)
endif()
if(WFLO_NATIVE)
  target_compile_options(wflo PRIVATE -march=native)
endif()
if(WFLO_WERROR)
  target_compile_options(wflo PRIVATE -Werror)
endif()
if(WFLO_SANITIZE)
  target_compile_options(wflo PRIVATE -fsanitize=${WFLO_SANITIZE} -fno-omit-frame-pointer -g -O1)
  target_link_options(wflo PRIVATE -fsanitize=${WFLO_SANITIZE})
  if(WFLO_SANITIZE MATCHES "undefined")
    target_compile_options(wflo PRIVATE -fno-sanitize-recover=undefined)
  endif()
endif()

enable_testing()
add_test(NAME selftest COMMAND wflo selftest)
add_test(NAME kernel_reference
         COMMAND wflo refcheck ${CMAKE_SOURCE_DIR}/tests/reference_jensen.csv)
# end-to-end smoke tests of the CLI (exit code 0 and well-formed CSV header)
add_test(NAME bench_smoke
         COMMAND wflo bench --instances 5:8 --layout-dir "" --budget 2000 --sa-runs 2 --sa-steps-per-node 200)
add_test(NAME multiseed_smoke
         COMMAND wflo multiseed --n-side 8 --turbines 10 --seeds 2 --budget 500 --sa-lambda-mults 0.1)
# invalid input must be rejected with exit code 2 (not crash, not run)
foreach(m 99999 0)
  add_test(NAME reject_turbines_${m} COMMAND wflo multiseed --n-side 8 --turbines ${m})
  set_tests_properties(reject_turbines_${m} PROPERTIES PASS_REGULAR_EXPRESSION "error: (need 0 < turbines|--turbines: .*out of range)")
endforeach()
add_test(NAME reject_nan_eps COMMAND wflo bench --instances 5:8 --eps nan)
set_tests_properties(reject_nan_eps PROPERTIES PASS_REGULAR_EXPRESSION "error: --eps: not a finite number")
add_test(NAME reject_bad_ct COMMAND wflo bench --instances 5:8 --ct 1.5)
set_tests_properties(reject_bad_ct PROPERTIES PASS_REGULAR_EXPRESSION "error: invalid wake configuration: ct")

add_test(NAME refcheck_paper COMMAND wflo refcheck-paper ${CMAKE_SOURCE_DIR}/tests/reference_paper.csv)
add_test(NAME paper_A4_matches_published COMMAND wflo paper --farm A --L 4)
set_tests_properties(paper_A4_matches_published PROPERTIES PASS_REGULAR_EXPRESSION "MATCH")
add_test(NAME paper_B7_matches_published COMMAND wflo paper --farm B --L 7)
set_tests_properties(paper_B7_matches_published PROPERTIES PASS_REGULAR_EXPRESSION "MATCH")
add_test(NAME paper_smoke COMMAND wflo paper --farm A --L 7 --seeds 2 --budget 300 --bb-max-n 0 --sa-lambda-mults 0.2)
# CSV well-formedness: every row of every CSV mode must have exactly the header's column count
find_program(PYTHON3 python3)
if(PYTHON3)
  add_test(NAME csv_bench_wellformed COMMAND sh -c
    "$<TARGET_FILE:wflo> bench --instances 5:8 --layout-dir '' --budget 1000 --sa-runs 1 --sa-steps-per-node 50 2>/dev/null | ${PYTHON3} ${CMAKE_SOURCE_DIR}/tests/check_csv.py")
  add_test(NAME csv_multiseed_wellformed COMMAND sh -c
    "$<TARGET_FILE:wflo> multiseed --n-side 8 --turbines 10 --seeds 2 --tune-seeds 1 --budget 300 --pt-rounds-grid 40,80 --sa-lambda-mults 0.1,0.5 2>/dev/null | ${PYTHON3} ${CMAKE_SOURCE_DIR}/tests/check_csv.py")
endif()
add_test(NAME proxycheck_smoke COMMAND wflo proxycheck --n-side 8 --turbines 10 --layouts 40 --seeds 2 --sa-seconds 0.05)
add_test(NAME reject_power_curve COMMAND wflo proxycheck --n-side 8 --power-curve 20:12:25)
set_tests_properties(reject_power_curve PROPERTIES PASS_REGULAR_EXPRESSION "error: power curve needs")
# strict CLI parsing
add_test(NAME reject_rose_junk COMMAND wflo bench --instances 5:8 --rose "0:9:0.5x")
set_tests_properties(reject_rose_junk PROPERTIES PASS_REGULAR_EXPRESSION "error: bad --rose entry")
add_test(NAME reject_negative_attempts COMMAND wflo bench --instances 5:8 --pt-attempts -5)
set_tests_properties(reject_negative_attempts PROPERTIES PASS_REGULAR_EXPRESSION "error: --pt-attempts: .*out of range")
add_test(NAME reject_huge_replicas COMMAND wflo bench --instances 5:8 --replicas 99999999999)
set_tests_properties(reject_huge_replicas PROPERTIES PASS_REGULAR_EXPRESSION "error: --replicas: .*out of range")
