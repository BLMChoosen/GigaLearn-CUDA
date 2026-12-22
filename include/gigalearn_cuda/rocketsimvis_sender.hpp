#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace gigalearn_cuda {

class GpuEnvSet;

struct RocketSimVisConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 9273;
    bool send_boost_pads = true;
    bool send_rotation = true;
    std::string gamemode = "soccar";
};

class RocketSimVisSender {
public:
    explicit RocketSimVisSender(const RocketSimVisConfig& config = {});
    ~RocketSimVisSender() noexcept;

    RocketSimVisSender(const RocketSimVisSender&) = delete;
    RocketSimVisSender& operator=(const RocketSimVisSender&) = delete;
    RocketSimVisSender(RocketSimVisSender&& other) noexcept;
    RocketSimVisSender& operator=(RocketSimVisSender&& other) noexcept;

    [[nodiscard]] std::string build_env_json(GpuEnvSet& env, uint32_t env_idx) const;
    void send_env(GpuEnvSet& env, uint32_t env_idx);
    void send_json(const std::string& json_payload);
    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept { return socket_handle_ != -1; }
    [[nodiscard]] const RocketSimVisConfig& config() const noexcept { return config_; }

private:
    RocketSimVisConfig config_{};
    std::intptr_t socket_handle_ = -1;
    bool wsa_initialized_ = false;
    alignas(8) std::array<std::uint8_t, 128> peer_addr_{};
    int peer_addr_len_ = 0;
};

} // namespace gigalearn_cuda
