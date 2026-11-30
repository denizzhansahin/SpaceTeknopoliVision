#include "test_framework.hpp"
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
    std::cout << "========================================================\n";
    std::cout << " SpaceTeknopoliVision (STV) - Phase 1 Verification Suite\n";
    std::cout << " Modern C++20 Core, Zero-Copy & STV-Imaging Tests\n";
    std::cout << "========================================================\n\n";

    const auto& tests = stv::testing::TestRegistry::instance().tests();
    int passed = 0;
    int failed = 0;

    auto total_start = std::chrono::high_resolution_clock::now();

    for (const auto& t : tests) {
        std::cout << "[ RUN      ] " << t.suite << "." << t.name << "\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        try {
            t.func();
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "\033[32m[       OK ]\033[0m " << t.suite << "." << t.name 
                      << " (" << std::fixed << std::setprecision(3) << ms << " ms)\n";
            passed++;
        } catch (const std::exception& e) {
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cerr << "\033[31m[  FAILED  ]\033[0m " << t.suite << "." << t.name 
                      << " (" << std::fixed << std::setprecision(3) << ms << " ms)\n";
            std::cerr << "\033[31m             " << e.what() << "\033[0m\n";
            failed++;
        }
    }

    auto total_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    std::cout << "\n--------------------------------------------------------\n";
    std::cout << "Test Summary: " << tests.size() << " total | "
              << "\033[32m" << passed << " passed\033[0m | "
              << (failed > 0 ? "\033[31m" : "\033[32m") << failed << " failed\033[0m"
              << " (" << std::fixed << std::setprecision(2) << total_ms << " ms total)\n";
    std::cout << "--------------------------------------------------------\n";

    return (failed == 0) ? 0 : 1;
}
