#pragma once
// Tiny shared test framework (no external dependencies).
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <cutc/ir/error.hpp>

inline int g_checks = 0;
inline int g_failed = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failed;                                                              \
      std::printf("    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
    }                                                                          \
  } while (0)

// Expects `expr` to throw CompileError whose message contains `needle`.
#define CHECK_THROWS(expr, needle)                                                         \
  do {                                                                                     \
    ++g_checks;                                                                            \
    bool ok_ = false;                                                                      \
    std::string msg_;                                                                      \
    try {                                                                                  \
      (void)(expr);                                                                        \
    } catch (const CompileError& e_) {                                                     \
      msg_ = e_.what();                                                                    \
      ok_ = msg_.find(needle) != std::string::npos;                                        \
    }                                                                                      \
    if (!ok_) {                                                                            \
      ++g_failed;                                                                          \
      std::printf("    CHECK_THROWS FAILED %s:%d: `%s` did not throw with \"%s\" (got: %s)\n", \
                  __FILE__, __LINE__, #expr, needle, msg_.c_str());                        \
    }                                                                                      \
  } while (0)


struct TestCase {
  const char* name;
  std::function<void()> fn;
};

inline int run_tests(const std::vector<TestCase>& tests) {
  for (const auto& [name, fn] : tests) {
    const int before = g_failed;
    try {
      fn();
    } catch (const std::exception& e) {
      ++g_failed;
      std::printf("    UNEXPECTED EXCEPTION: %s\n", e.what());
    }
    std::printf("[%s] %s\n", g_failed == before ? " OK " : "FAIL", name);
    std::fflush(stdout);
  }
  std::printf("\n%d checks, %d failure(s)\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
