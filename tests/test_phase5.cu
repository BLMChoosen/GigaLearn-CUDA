// Phase 5A core test driver (CUDA/C++ without LibTorch).
#include <exception>
#include <iostream>

int run_phase5_setter_tests();
int run_phase5_detector_tests();

int main() {
    int failures = 0;
    try {
        failures += run_phase5_setter_tests();
        failures += run_phase5_detector_tests();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "phase5 tests passed\n";
    return 0;
}
