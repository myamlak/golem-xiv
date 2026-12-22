add_library(qcx-correlation ${QCX_MODULE_LIBRARY_TYPE}
  src/two_site_function.cpp
  src/static_correlation.cpp
  src/hole_moment.cpp
  src/determinant_fit.cpp
  src/molecular_static_correlation.cpp
  src/oscillator_field.cpp
)
target_include_directories(qcx-correlation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(qcx-correlation PUBLIC cxx_std_23)
# The two cores (the two-site function with its pair space, the oscillator with
# its field energy) are dense algebra. The molecular entry points on top of them
# read the grid's basis-function values and the direct exchange build, which
# places the module after integrals and before scf.
target_link_libraries(qcx-correlation PUBLIC
    qcx-core qcx-linalg qcx-molecule qcx-basisset qcx-grid qcx-integrals)

target_precompile_headers(qcx-correlation PRIVATE
    <qcx/correlation/static_correlation.hpp>)

if (QCX_BUILD_TESTS AND TARGET gtest)
    add_executable(qcx-correlation-tests
      tests/two_site_function_test.cpp
      tests/static_correlation_test.cpp
      tests/hole_moment_test.cpp
      tests/determinant_fit_test.cpp
      tests/molecular_static_correlation_test.cpp
      tests/oscillator_field_test.cpp
    )
    target_link_libraries(qcx-correlation-tests PRIVATE
        ${QCX_LINK_correlation} gtest gtest_main qcx-test-fixtures)
    target_compile_definitions(qcx-correlation-tests PRIVATE
        QcxBasisDataDir="${CMAKE_SOURCE_DIR}/data/basis"
        QcxCorrelationTestData="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    target_precompile_headers(qcx-correlation-tests PRIVATE <gtest/gtest.h>)
    qcx_apply_asan_runtime(qcx-correlation-tests)
    qcx_apply_blas_runtime(qcx-correlation-tests)
    include(GoogleTest)
    gtest_discover_tests(qcx-correlation-tests
        DISCOVERY_TIMEOUT ${QCX_TEST_DISCOVERY_TIMEOUT_SECONDS}
        PROPERTIES TIMEOUT ${QCX_TEST_TIMEOUT_SECONDS})
endif()
