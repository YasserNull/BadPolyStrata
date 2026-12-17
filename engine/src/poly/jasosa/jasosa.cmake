# src/poly/jasosa/jasosa.cmake - the penalty spy (README.md here): its library, jasosa_tool and tests.  strata_poly()
# includes it; the paths are from engine/.  Nothing in strata-poly links it yet, so it changes no build of the engine.
set(POLY_JASOSA_SOURCES
  src/poly/jasosa/jasosa.cpp
  src/poly/jasosa/key.cpp
  src/poly/jasosa/fingerprint.cpp
  src/poly/jasosa/trace.cpp
  src/poly/jasosa/spy.cpp
  src/poly/jasosa/calibrate.cpp
  src/poly/jasosa/hook.cpp)
if(STRATA_BUILD_TESTS OR STRATA_BUILD_POLY)
  add_library(poly_jasosa STATIC ${POLY_JASOSA_SOURCES})
  target_include_directories(poly_jasosa PUBLIC src/poly/jasosa)
  add_executable(jasosa_tool src/poly/jasosa/tool.cpp)
  target_link_libraries(jasosa_tool PRIVATE poly_jasosa)
endif()
if(STRATA_BUILD_TESTS)
  add_executable(poly_jasosa_test src/poly/jasosa/jasosa_test.cpp)
  target_link_libraries(poly_jasosa_test PRIVATE poly_jasosa)
  add_test(NAME poly_jasosa_test COMMAND poly_jasosa_test)
endif()
