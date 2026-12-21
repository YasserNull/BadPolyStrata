# src/jasosa/jasosa.cmake - the penalty spy (README.md here): its library, jasosa_tool and tests.  strata_poly()
# includes it; the paths are from engine/.  Nothing in strata-poly links it yet, so it changes no build of the engine.
set(POLY_JASOSA_SOURCES
  src/jasosa/jasosa.cpp
  src/jasosa/key.cpp
  src/jasosa/fingerprint.cpp
  src/jasosa/trace.cpp
  src/jasosa/spy.cpp
  src/jasosa/facts.cpp
  src/jasosa/calibrate.cpp
  src/jasosa/hook.cpp
  src/jasosa/loop.cpp
  src/jasosa/notes.cpp
  src/jasosa/resume.cpp
  src/jasosa/answer.cpp
  src/jasosa/find.cpp
  src/jasosa/judge.cpp
  src/jasosa/learn.cpp
  src/jasosa/trials.cpp
  src/jasosa/steplog.cpp
  src/jasosa/serve.cpp
  src/jasosa/text.cpp)
if(STRATA_BUILD_TESTS OR STRATA_BUILD_POLY)
  add_library(poly_jasosa STATIC ${POLY_JASOSA_SOURCES})
  target_include_directories(poly_jasosa PUBLIC src/jasosa PRIVATE include)   # include: text.cpp's GGUF reader
  add_executable(jasosa_tool src/jasosa/tool.cpp)
  target_link_libraries(jasosa_tool PRIVATE poly_jasosa)
endif()
if(STRATA_BUILD_TESTS)
  add_executable(poly_jasosa_test src/jasosa/jasosa_test.cpp)
  target_link_libraries(poly_jasosa_test PRIVATE poly_jasosa)
  add_test(NAME poly_jasosa_test COMMAND poly_jasosa_test)
  add_executable(jasosa_toy_poly src/jasosa/toy_poly.cpp)   # a stand-in for strata-poly: learn and find end to end on a CPU
  target_link_libraries(jasosa_toy_poly PRIVATE poly_jasosa)
  add_test(NAME jasosa_learn_toy
           COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/src/jasosa/tests/learn_toy.sh
                   $<TARGET_FILE:jasosa_tool> $<TARGET_FILE:jasosa_toy_poly>
                   ${CMAKE_CURRENT_BINARY_DIR}/jasosa_learn_toy)
  add_test(NAME jasosa_serve_toy   # the JASOSA line of --serve (serve.hpp), with toy_poly --serve
           COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/src/jasosa/tests/serve_toy.sh
                   $<TARGET_FILE:jasosa_tool> $<TARGET_FILE:jasosa_toy_poly>
                   ${CMAKE_CURRENT_BINARY_DIR}/jasosa_serve_toy)
  add_test(NAME jasosa_facts_toy   # fact records (FACTS.md): capture=, jasosa_tool fact, a note from the prompt
           COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/src/jasosa/tests/facts_toy.sh
                   $<TARGET_FILE:jasosa_tool> $<TARGET_FILE:jasosa_toy_poly>
                   ${CMAKE_CURRENT_BINARY_DIR}/jasosa_facts_toy)
endif()
