#include "gigalearn_cuda/rocketsimvis_sender.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gigalearn_cuda {

namespace {

static_assert(sizeof(sockaddr_storage) <= 128,
              "peer_addr_ inline storage must fit sockaddr_storage");

[[nodiscard]] std::string format_socket_error(int err_code) {
#if defined(_WIN32)
    return "WSA error " + std::to_string(err_code);
#else
    return std::string(std::strerror(err_code)) + " (errno " + std::to_string(err_code) + ")";
#endif
}

[[nodiscard]] int last_socket_error() noexcept {
#if defined(_WIN32)
    return WSAGetLastError();
#else
    return errno;
#endif
}

[[nodiscard]] float sanitize_float(float value) noexcept {
    if (!std::isfinite(value)) {
        return 0.0f;
    }
    return (value == 0.0f) ? 0.0f : value;
}

void append_float(std::string& out, float value) {
    const float clean = sanitize_float(value);
    char buf[32];
    const auto res = std::to_chars(buf, buf + sizeof(buf), clean);
    if (res.ec != std::errc{}) {
        out.append("0");
        return;
    }
    out.append(buf, static_cast<std::size_t>(res.ptr - buf));
}

void append_vec3(std::string& out, float x, float y, float z) {
    out.push_back('[');
    append_float(out, x);
    out.push_back(',');
    append_float(out, y);
    out.push_back(',');
    append_float(out, z);
    out.push_back(']');
}

void append_json_string(std::string& out, const std::string& text) {
    out.push_back('"');
    for (unsigned char c : text) {
        switch (c) {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\b':
            out.append("\\b");
            break;
        case '\f':
            out.append("\\f");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        default:
            if (c < 0x20U) {
                static constexpr char kHex[] = "0123456789abcdef";
                out.append("\\u00");
                out.push_back(kHex[(c >> 4) & 0x0FU]);
                out.push_back(kHex[c & 0x0FU]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

struct BasisVectors {
    std::array<float, 3> forward{};
    std::array<float, 3> up{};
};

[[nodiscard]] BasisVectors quat_to_forward_up(const rocketsim_cuda::Quat& q) noexcept {
    float qw = sanitize_float(q.w);
    float qx = sanitize_float(q.x);
    float qy = sanitize_float(q.y);
    float qz = sanitize_float(q.z);

    const float norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (!std::isfinite(norm) || norm < 1e-8f) {
        qw = 1.0f;
        qx = 0.0f;
        qy = 0.0f;
        qz = 0.0f;
    } else {
        const float inv = 1.0f / norm;
        qw *= inv;
        qx *= inv;
        qy *= inv;
        qz *= inv;
    }

    const float xx = qx * qx;
    const float yy = qy * qy;
    const float zz = qz * qz;
    const float xy = qx * qy;
    const float xz = qx * qz;
    const float yz = qy * qz;
    const float wx = qw * qx;
    const float wy = qw * qy;
    const float wz = qw * qz;

    BasisVectors basis;
    basis.forward = {
        1.0f - 2.0f * (yy + zz),
        2.0f * (xy + wz),
        2.0f * (xz - wy),
    };
    basis.up = {
        2.0f * (xz + wy),
        2.0f * (yz - wx),
        1.0f - 2.0f * (xx + yy),
    };
    return basis;
}

void append_phys_json(
    std::string& out,
    const rocketsim_cuda::Vec3& pos,
    const rocketsim_cuda::Quat& quat,
    const rocketsim_cuda::Vec3& vel,
    const rocketsim_cuda::Vec3& ang_vel,
    bool send_rotation)
{
    out.append("{\"pos\":");
    append_vec3(out, pos.x, pos.y, pos.z);
    if (send_rotation) {
        const BasisVectors basis = quat_to_forward_up(quat);
        out.append(",\"forward\":");
        append_vec3(out, basis.forward[0], basis.forward[1], basis.forward[2]);
        out.append(",\"up\":");
        append_vec3(out, basis.up[0], basis.up[1], basis.up[2]);
    }
    out.append(",\"vel\":");
    append_vec3(out, vel.x, vel.y, vel.z);
    out.append(",\"ang_vel\":");
    append_vec3(out, ang_vel.x, ang_vel.y, ang_vel.z);
    out.push_back('}');
}

} // namespace

RocketSimVisSender::RocketSimVisSender(const RocketSimVisConfig& config)
    : config_(config)
{
    if (config_.host.empty()) {
        throw std::invalid_argument("RocketSimVisConfig::host must not be empty");
    }
    if (config_.port == 0U) {
        throw std::invalid_argument("RocketSimVisConfig::port must be in [1, 65535]");
    }
    if (config_.gamemode.empty()) {
        throw std::invalid_argument("RocketSimVisConfig::gamemode must not be empty");
    }

#if defined(_WIN32)
    WSADATA wsa_data{};
    const int wsa_err = WSAStartup(MAKEWORD(2, 2), &wsa_data);
    if (wsa_err != 0) {
        throw std::runtime_error("WSAStartup failed: " + format_socket_error(wsa_err));
    }
    wsa_initialized_ = true;
#endif

    try {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_DGRAM;
        hints.ai_protocol = IPPROTO_UDP;

        const std::string port_str = std::to_string(config_.port);
        addrinfo* resolved = nullptr;
        const int gai_err = ::getaddrinfo(config_.host.c_str(), port_str.c_str(), &hints, &resolved);
        if (gai_err != 0 || resolved == nullptr) {
            throw std::runtime_error(
                "Failed to resolve RocketSimVis target '" + config_.host + ":" + port_str +
                "' (getaddrinfo code " + std::to_string(gai_err) + ")");
        }

        const addrinfo* chosen = nullptr;
        for (const addrinfo* it = resolved; it != nullptr; it = it->ai_next) {
            if (it->ai_family == AF_INET && it->ai_addr != nullptr &&
                it->ai_addrlen <= peer_addr_.size()) {
                chosen = it;
                break;
            }
        }
        if (chosen == nullptr) {
            for (const addrinfo* it = resolved; it != nullptr; it = it->ai_next) {
                if (it->ai_addr != nullptr && it->ai_addrlen <= peer_addr_.size()) {
                    chosen = it;
                    break;
                }
            }
        }
        if (chosen == nullptr) {
            ::freeaddrinfo(resolved);
            throw std::runtime_error(
                "No usable UDP address found for '" + config_.host + ":" + port_str + "'");
        }

#if defined(_WIN32)
        const SOCKET sock = ::socket(chosen->ai_family, chosen->ai_socktype, chosen->ai_protocol);
        if (sock == INVALID_SOCKET) {
            const int err = last_socket_error();
            ::freeaddrinfo(resolved);
            throw std::runtime_error("Failed to create UDP socket: " + format_socket_error(err));
        }
        socket_handle_ = static_cast<std::intptr_t>(sock);
#else
        const int sock = ::socket(chosen->ai_family, chosen->ai_socktype, chosen->ai_protocol);
        if (sock < 0) {
            const int err = last_socket_error();
            ::freeaddrinfo(resolved);
            throw std::runtime_error("Failed to create UDP socket: " + format_socket_error(err));
        }
        socket_handle_ = static_cast<std::intptr_t>(sock);
#endif

        peer_addr_.fill(0);
        std::memcpy(peer_addr_.data(), chosen->ai_addr, chosen->ai_addrlen);
        peer_addr_len_ = static_cast<int>(chosen->ai_addrlen);
        ::freeaddrinfo(resolved);
    } catch (...) {
        close();
        throw;
    }
}

RocketSimVisSender::~RocketSimVisSender() noexcept {
    close();
}

RocketSimVisSender::RocketSimVisSender(RocketSimVisSender&& other) noexcept
    : config_(std::move(other.config_))
    , socket_handle_(std::exchange(other.socket_handle_, -1))
    , wsa_initialized_(std::exchange(other.wsa_initialized_, false))
    , peer_addr_(other.peer_addr_)
    , peer_addr_len_(std::exchange(other.peer_addr_len_, 0))
{
    other.peer_addr_.fill(0);
}

RocketSimVisSender& RocketSimVisSender::operator=(RocketSimVisSender&& other) noexcept {
    if (this != &other) {
        close();
        config_ = std::move(other.config_);
        socket_handle_ = std::exchange(other.socket_handle_, -1);
        wsa_initialized_ = std::exchange(other.wsa_initialized_, false);
        peer_addr_ = other.peer_addr_;
        peer_addr_len_ = std::exchange(other.peer_addr_len_, 0);
        other.peer_addr_.fill(0);
    }
    return *this;
}

void RocketSimVisSender::close() noexcept {
    if (socket_handle_ != -1) {
#if defined(_WIN32)
        ::closesocket(static_cast<SOCKET>(socket_handle_));
#else
        ::close(static_cast<int>(socket_handle_));
#endif
        socket_handle_ = -1;
    }
    peer_addr_len_ = 0;
    peer_addr_.fill(0);
#if defined(_WIN32)
    if (wsa_initialized_) {
        ::WSACleanup();
        wsa_initialized_ = false;
    }
#else
    wsa_initialized_ = false;
#endif
}

std::string RocketSimVisSender::build_env_json(GpuEnvSet& env, uint32_t env_idx) const {
    if (env_idx >= env.num_envs()) {
        throw std::out_of_range(
            "RocketSimVisSender::build_env_json env_idx=" + std::to_string(env_idx) +
            " out of range for num_envs=" + std::to_string(env.num_envs()));
    }

    const uint32_t cars_per_env = env.cars_per_env();
    auto& sim = env.sim_context();

    rocketsim_cuda::BallStatePOD ball{};
    sim.CopyBallStateToHost(&ball, env_idx, 1);

    std::vector<rocketsim_cuda::CarStatePOD> cars(cars_per_env);
    if (cars_per_env > 0U) {
        sim.CopyCarStateToHost(cars.data(), env_idx * cars_per_env, cars_per_env);
    }

    std::array<uint8_t, constants::MAX_BOOST_PADS> pad_active{};
    if (config_.send_boost_pads) {
        const uint8_t* const d_pads = sim.GetArenaState().pad_is_active;
        if (d_pads != nullptr) {
            GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
                pad_active.data(),
                d_pads + static_cast<std::size_t>(env_idx) * constants::MAX_BOOST_PADS,
                constants::MAX_BOOST_PADS * sizeof(uint8_t),
                cudaMemcpyDeviceToHost,
                env.stream()));
            GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        }
    }

    std::string json;
    json.reserve(512 + static_cast<std::size_t>(cars_per_env) * 320);

    json.append("{\"gamemode\":");
    append_json_string(json, config_.gamemode);

    json.append(",\"ball_phys\":");
    append_phys_json(json, ball.pos, ball.quat, ball.vel, ball.ang_vel, config_.send_rotation);

    json.append(",\"cars\":[");
    for (uint32_t i = 0; i < cars_per_env; ++i) {
        if (i > 0U) {
            json.push_back(',');
        }
        const auto& car = cars[i];
        const float boost_amount = std::clamp(sanitize_float(car.boost), 0.0f, constants::BOOST_MAX);
        const bool on_ground = (car.is_on_ground != 0U);
        const bool is_demoed = (car.is_demoed != 0U);
        const bool has_flipped_or_double_jumped =
            (car.has_flipped != 0U) || (car.has_double_jumped != 0U);

        json.append("{\"team_num\":");
        json.append(std::to_string(static_cast<int>(car.team)));
        json.append(",\"phys\":");
        append_phys_json(json, car.pos, car.quat, car.vel, car.ang_vel, config_.send_rotation);
        json.append(",\"boost_amount\":");
        append_float(json, boost_amount);
        json.append(",\"on_ground\":");
        json.append(on_ground ? "true" : "false");
        json.append(",\"is_demoed\":");
        json.append(is_demoed ? "true" : "false");
        json.append(",\"has_flipped_or_double_jumped\":");
        json.append(has_flipped_or_double_jumped ? "true" : "false");
        json.push_back('}');
    }
    json.push_back(']');

    if (config_.send_boost_pads) {
        json.append(",\"boost_pad_states\":[");
        for (uint32_t p = 0; p < constants::MAX_BOOST_PADS; ++p) {
            if (p > 0U) {
                json.push_back(',');
            }
            const uint8_t rsim_idx = constants::BLUE_TO_RLGYM_PAD_ORDER[p];
            const bool active = (pad_active[rsim_idx] != 0U);
            json.append(active ? "true" : "false");
        }
        json.push_back(']');
    }

    json.push_back('}');
    return json;
}

void RocketSimVisSender::send_json(const std::string& json_payload) {
    if (socket_handle_ == -1 || peer_addr_len_ <= 0) {
        throw std::runtime_error("RocketSimVisSender socket is closed");
    }

    const auto* addr_ptr = reinterpret_cast<const sockaddr*>(peer_addr_.data());
#if defined(_WIN32)
    const int sent = ::sendto(
        static_cast<SOCKET>(socket_handle_),
        json_payload.data(),
        static_cast<int>(json_payload.size()),
        0,
        addr_ptr,
        peer_addr_len_);
    if (sent == SOCKET_ERROR) {
        throw std::runtime_error("UDP sendto failed: " + format_socket_error(last_socket_error()));
    }
#else
    const ssize_t sent = ::sendto(
        static_cast<int>(socket_handle_),
        json_payload.data(),
        json_payload.size(),
        0,
        addr_ptr,
        static_cast<socklen_t>(peer_addr_len_));
    if (sent < 0) {
        throw std::runtime_error("UDP sendto failed: " + format_socket_error(last_socket_error()));
    }
#endif
    if (static_cast<std::size_t>(sent) != json_payload.size()) {
        throw std::runtime_error(
            "UDP sendto truncated datagram: sent " + std::to_string(sent) +
            " of " + std::to_string(json_payload.size()) + " bytes");
    }
}

void RocketSimVisSender::send_env(GpuEnvSet& env, uint32_t env_idx) {
    const std::string payload = build_env_json(env, env_idx);
    send_json(payload);
}

} // namespace gigalearn_cuda
