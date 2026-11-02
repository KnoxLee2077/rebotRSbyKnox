#include <exception>
#include <iostream>

#include "motorbridge/motorbridge.hpp"

// Metadata only: do not construct a Controller or open a hardware transport.
int main() {
  try {
    const auto version = motorbridge::abi_version();
    const auto capabilities = motorbridge::abi_capabilities_json();
    if (version.empty() || capabilities.empty()) {
      std::cerr << "MotorBridge returned empty ABI metadata.\n";
      return 1;
    }
    std::cout << "ReBotRS / MotorBridge ABI: " << version << '\n'
              << "Capabilities: " << capabilities << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "SDK check failed: " << error.what() << '\n';
    return 1;
  }
}
