#pragma once

#include <iostream>
#include <vector>
#include <string>
#include <functional>
#include <chrono>
#include <cmath>
#include <sstream>

namespace stv::testing {

struct TestInfo {
    std::string suite;
    std::string name;
    std::function<void()> func;
};

class TestRegistry {
public:
    static TestRegistry& instance() {
        static TestRegistry reg;
        return reg;
    }

    void register_test(std::string suite, std::string name, std::function<void()> func) {
        tests_.push_back({std::move(suite), std::move(name), std::move(func)});
    }

    const std::vector<TestInfo>& tests() const {
        return tests_;
    }

private:
    std::vector<TestInfo> tests_;
};

struct TestFailure {
    std::string expression;
    std::string file;
    int line;
    std::string message;
};

inline void fail_test(const char* expr, const char* file, int line, const std::string& msg = "") {
    std::ostringstream ss;
    ss << "Assertion failed: (" << expr << ") at " << file << ":" << line;
    if (!msg.empty()) {
        ss << " - " << msg;
    }
    throw std::runtime_error(ss.str());
}

} // namespace stv::testing

#define STV_TEST(suite, name) \
    void test_##suite##_##name(); \
    namespace { \
        struct Reg_##suite##_##name { \
            Reg_##suite##_##name() { \
                ::stv::testing::TestRegistry::instance().register_test(#suite, #name, test_##suite##_##name); \
            } \
        } global_reg_##suite##_##name; \
    } \
    void test_##suite##_##name()

#define ASSERT_TRUE(expr) \
    do { \
        if (!(expr)) { \
            ::stv::testing::fail_test(#expr, __FILE__, __LINE__); \
        } \
    } while(0)

#define ASSERT_FALSE(expr) \
    do { \
        if (expr) { \
            ::stv::testing::fail_test("!(" #expr ")", __FILE__, __LINE__); \
        } \
    } while(0)

#define ASSERT_EQ(a, b) \
    do { \
        if (!((a) == (b))) { \
            std::ostringstream _ss; \
            _ss << "Expected: " << (a) << " == " << (b); \
            ::stv::testing::fail_test(#a " == " #b, __FILE__, __LINE__, _ss.str()); \
        } \
    } while(0)

#define ASSERT_NE(a, b) \
    do { \
        if ((a) == (b)) { \
            std::ostringstream _ss; \
            _ss << "Expected: " << (a) << " != " << (b); \
            ::stv::testing::fail_test(#a " != " #b, __FILE__, __LINE__, _ss.str()); \
        } \
    } while(0)

#define ASSERT_NEAR(a, b, eps) \
    do { \
        double _diff = std::abs(static_cast<double>(a) - static_cast<double>(b)); \
        if (_diff > (eps)) { \
            std::ostringstream _ss; \
            _ss << "Expected |" << (a) << " - " << (b) << "| <= " << (eps) << ", but diff is " << _diff; \
            ::stv::testing::fail_test(#a " ~ " #b, __FILE__, __LINE__, _ss.str()); \
        } \
    } while(0)

#define ASSERT_OK(status_expr) \
    do { \
        auto _st = (status_expr); \
        if (!_st.ok()) { \
            ::stv::testing::fail_test(#status_expr ".ok()", __FILE__, __LINE__, _st.message()); \
        } \
    } while(0)
