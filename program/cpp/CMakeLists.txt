# Standalone build and tests of the parts of the correlation module that need
# no integrals: only the headers of a qcx checkout are used.
#   cmake -S . -B build -DQCX_SOURCE_DIR=<qcx> -DEIGEN_DIR=<eigen> -DGTEST_DIR=<googletest>
cmake_minimum_required(VERSION 3.27)
project(qcx-correlation-standalone LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
add_subdirectory(${GTEST_DIR} gtest EXCLUDE_FROM_ALL)
set(_parts two_site_function static_correlation hole_moment determinant_fit)
add_executable(correlation-tests)
foreach (_part IN LISTS _parts)
    target_sources(correlation-tests PRIVATE
        correlation/src/${_part}.cpp correlation/tests/${_part}_test.cpp)
endforeach()
target_include_directories(correlation-tests PRIVATE
    correlation/include ${QCX_SOURCE_DIR}/core/include)
target_include_directories(correlation-tests SYSTEM PRIVATE ${EIGEN_DIR})
target_compile_definitions(correlation-tests PRIVATE
    QcxCorrelationTestData="${CMAKE_CURRENT_SOURCE_DIR}/correlation/tests/data")
target_compile_options(correlation-tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(correlation-tests PRIVATE gtest gtest_main)
