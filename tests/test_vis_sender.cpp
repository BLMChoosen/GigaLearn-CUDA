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
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace gigalearn_cuda;

[[noreturn]] void fail_with(const std::string& msg, const char* file, int line) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define VIS_TEST_CHECK(cond)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fail_with(std::string("Check failed: ") + #cond, __FILE__, __LINE__); \
        }                                                                      \
    } while (false)

#define VIS_TEST_CHECK_MSG(cond, msg_expr)                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream _oss;                                           \
            _oss << msg_expr;                                                  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

#define VIS_TEST_CHECK_NEAR(actual, expected, tol)                             \
    do {                                                                       \
        const double _a = static_cast<double>(actual);                         \
        const double _e = static_cast<double>(expected);                       \
        const double _t = static_cast<double>(tol);                            \
        if (!std::isfinite(_a) || std::fabs(_a - _e) > _t) {                   \
            std::ostringstream _oss;                                           \
            _oss << "Check near failed: " << #actual << "=" << _a              \
                 << " vs expected " << #expected << "=" << _e                  \
                 << " (diff=" << std::fabs(_a - _e) << ", tol=" << _t << ")";  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

class LoopbackUdpReceiver {
public:
    LoopbackUdpReceiver() {
#if defined(_WIN32)
        WSADATA wsa_data{};
        VIS_TEST_CHECK_MSG(WSAStartup(MAKEWORD(2, 2), &wsa_data) == 0, "WSAStartup failed");
        wsa_init_ = true;
        sock_ = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        VIS_TEST_CHECK_MSG(sock_ != INVALID_SOCKET, "socket() failed");

        const DWORD timeout_ms = 2000;
        VIS_TEST_CHECK_MSG(
            ::setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO,
                         reinterpret_cast<const char*>(&timeout_ms),
                         sizeof(timeout_ms)) == 0,
            "setsockopt(SO_RCVTIMEO) failed");
#else
        sock_ = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        VIS_TEST_CHECK_MSG(sock_ >= 0, "socket() failed");

        timeval tv{};
        tv.tv_sec = 2;
        tv.tv_usec = 0;
        VIS_TEST_CHECK_MSG(
            ::setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0,
            "setsockopt(SO_RCVTIMEO) failed");
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        VIS_TEST_CHECK_MSG(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1,
                           "inet_pton failed");
        VIS_TEST_CHECK_MSG(
            ::bind(sock_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0,
            "bind() failed");

        sockaddr_in bound{};
#if defined(_WIN32)
        int bound_len = sizeof(bound);
#else
        socklen_t bound_len = sizeof(bound);
#endif
        VIS_TEST_CHECK_MSG(
            ::getsockname(sock_, reinterpret_cast<sockaddr*>(&bound), &bound_len) == 0,
            "getsockname() failed");
        port_ = ntohs(bound.sin_port);
        VIS_TEST_CHECK(port_ != 0);
    }

    ~LoopbackUdpReceiver() noexcept {
#if defined(_WIN32)
        if (sock_ != INVALID_SOCKET) {
            ::closesocket(sock_);
            sock_ = INVALID_SOCKET;
        }
        if (wsa_init_) {
            ::WSACleanup();
            wsa_init_ = false;
        }
#else
        if (sock_ >= 0) {
            ::close(sock_);
            sock_ = -1;
        }
#endif
    }

    LoopbackUdpReceiver(const LoopbackUdpReceiver&) = delete;
    LoopbackUdpReceiver& operator=(const LoopbackUdpReceiver&) = delete;

    [[nodiscard]] uint16_t port() const noexcept { return port_; }

    [[nodiscard]] std::string recv_packet() const {
        std::array<char, 65536> buf{};
        sockaddr_in src{};
#if defined(_WIN32)
        int src_len = sizeof(src);
        const int n = ::recvfrom(
            sock_, buf.data(), static_cast<int>(buf.size()), 0,
            reinterpret_cast<sockaddr*>(&src), &src_len);
#else
        socklen_t src_len = sizeof(src);
        const ssize_t n = ::recvfrom(
            sock_, buf.data(), buf.size(), 0,
            reinterpret_cast<sockaddr*>(&src), &src_len);
#endif
        VIS_TEST_CHECK_MSG(n > 0, "recvfrom() failed or timed out");
        return std::string(buf.data(), static_cast<std::size_t>(n));
    }

private:
#if defined(_WIN32)
    SOCKET sock_ = INVALID_SOCKET;
    bool wsa_init_ = false;
#else
    int sock_ = -1;
#endif
    uint16_t port_ = 0;
};

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data;

    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(data); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

    [[nodiscard]] bool as_bool() const { return std::get<bool>(data); }
    [[nodiscard]] double as_number() const { return std::get<double>(data); }
    [[nodiscard]] const std::string& as_string() const { return std::get<std::string>(data); }
    [[nodiscard]] const Array& as_array() const { return std::get<Array>(data); }
    [[nodiscard]] const Object& as_object() const { return std::get<Object>(data); }

    [[nodiscard]] const JsonValue& at(const std::string& key) const {
        const auto& obj = as_object();
        const auto it = obj.find(key);
        VIS_TEST_CHECK_MSG(it != obj.end(), "Missing JSON key: " << key);
        return it->second;
    }

    [[nodiscard]] bool contains(const std::string& key) const {
        const auto& obj = as_object();
        return obj.find(key) != obj.end();
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : src_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue val = parse_value();
        skip_ws();
        VIS_TEST_CHECK_MSG(pos_ == src_.size(), "Trailing characters in JSON");
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        VIS_TEST_CHECK_MSG(pos_ < src_.size(), "Unexpected end of JSON");
        return src_[pos_];
    }

    char get() {
        const char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') {
            consume_literal("true");
            return JsonValue{true};
        }
        if (c == 'f') {
            consume_literal("false");
            return JsonValue{false};
        }
        if (c == 'n') {
            consume_literal("null");
            return JsonValue{nullptr};
        }
        return JsonValue{parse_number()};
    }

    void consume_literal(const char* lit) {
        for (const char* p = lit; *p != '\0'; ++p) {
            VIS_TEST_CHECK_MSG(get() == *p, "Invalid JSON literal, expected " << lit);
        }
    }

    std::string parse_string() {
        VIS_TEST_CHECK(get() == '"');
        std::string out;
        while (true) {
            const char c = get();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                const char esc = get();
                switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default:
                    fail_with(std::string("Unsupported escape in JSON string: ") + esc,
                              __FILE__, __LINE__);
                }
            } else {
                out.push_back(c);
            }
        }
    }

    double parse_number() {
        const std::size_t start = pos_;
        if (src_[pos_] == '-') {
            ++pos_;
        }
        VIS_TEST_CHECK_MSG(pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])),
                           "Invalid JSON number");
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            VIS_TEST_CHECK(pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])));
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            VIS_TEST_CHECK(pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_])));
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        const std::string tok = src_.substr(start, pos_ - start);
        char* end_ptr = nullptr;
        const double val = std::strtod(tok.c_str(), &end_ptr);
        VIS_TEST_CHECK_MSG(end_ptr == tok.c_str() + tok.size() && std::isfinite(val),
                           "Invalid finite JSON number: " << tok);
        return val;
    }

    JsonValue parse_array() {
        VIS_TEST_CHECK(get() == '[');
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            const char c = get();
            if (c == ']') {
                break;
            }
            VIS_TEST_CHECK_MSG(c == ',', "Expected ',' or ']' in JSON array");
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        VIS_TEST_CHECK(get() == '{');
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue{std::move(obj)};
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            VIS_TEST_CHECK_MSG(get() == ':', "Expected ':' in JSON object");
            JsonValue val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char c = get();
            if (c == '}') {
                break;
            }
            VIS_TEST_CHECK_MSG(c == ',', "Expected ',' or '}' in JSON object");
        }
        return JsonValue{std::move(obj)};
    }

    const std::string& src_;
    std::size_t pos_ = 0;
};

void check_vec3_array(const JsonValue& arr_val, double x, double y, double z, double tol = 1e-4) {
    VIS_TEST_CHECK(arr_val.is_array());
    const auto& arr = arr_val.as_array();
    VIS_TEST_CHECK(arr.size() == 3);
    VIS_TEST_CHECK(arr[0].is_number() && arr[1].is_number() && arr[2].is_number());
    VIS_TEST_CHECK_NEAR(arr[0].as_number(), x, tol);
    VIS_TEST_CHECK_NEAR(arr[1].as_number(), y, tol);
    VIS_TEST_CHECK_NEAR(arr[2].as_number(), z, tol);
}

void test_loopback_udp_and_schema() {
    LoopbackUdpReceiver receiver;

    GpuEnvSetConfig env_cfg;
    env_cfg.num_envs = 4;
    env_cfg.cars_per_env = 2;
    env_cfg.default_tick_skip = 8;
    env_cfg.state_setter_mode = StateSetterMode::KickoffState;
    GpuEnvSet env(env_cfg);

    constexpr uint32_t kEnvIdx = 2;

    // Populate a distinct BallStatePOD and 2 CarStatePODs only in env_idx = 2.
    rocketsim_cuda::BallStatePOD ball{};
    ball.pos = rocketsim_cuda::Vec3(123.5f, -456.25f, 321.0f);
    ball.vel = rocketsim_cuda::Vec3(10.0f, -20.5f, 30.25f);
    ball.ang_vel = rocketsim_cuda::Vec3(0.5f, -1.25f, 2.0f);
    ball.quat = rocketsim_cuda::Quat(1.0f, 0.0f, 0.0f, 0.0f);
    env.sim_context().CopyBallStateToDevice(&ball, kEnvIdx, 1);

    const float kInvSqrt2 = 0.7071067811865475f;
    std::array<rocketsim_cuda::CarStatePOD, 2> cars{};
    cars[0].team = 0;
    cars[0].pos = rocketsim_cuda::Vec3(-1000.0f, -2000.0f, 17.5f);
    cars[0].vel = rocketsim_cuda::Vec3(400.0f, 50.0f, 0.0f);
    cars[0].ang_vel = rocketsim_cuda::Vec3(0.1f, -0.2f, 0.3f);
    // +90 deg yaw around +Z => forward = (0, 1, 0), up = (0, 0, 1)
    cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
    cars[0].boost = 72.5f;
    cars[0].is_on_ground = 0;
    cars[0].is_demoed = 1;
    cars[0].has_flipped = 1;
    cars[0].has_double_jumped = 0;

    cars[1].team = 1;
    cars[1].pos = rocketsim_cuda::Vec3(1500.0f, 2500.0f, 80.0f);
    cars[1].vel = rocketsim_cuda::Vec3(-300.0f, -100.0f, 25.0f);
    cars[1].ang_vel = rocketsim_cuda::Vec3(-0.4f, 0.8f, -1.6f);
    cars[1].quat = rocketsim_cuda::Quat(1.0f, 0.0f, 0.0f, 0.0f);
    cars[1].boost = 12.25f;
    cars[1].is_on_ground = 1;
    cars[1].is_demoed = 0;
    cars[1].has_flipped = 0;
    cars[1].has_double_jumped = 1;
    env.sim_context().CopyCarStateToDevice(cars.data(), kEnvIdx * 2, 2);

    // Clear specific RocketSim pad indices to verify BLUE_TO_RLGYM_PAD_ORDER permutation:
    // BLUE_TO_RLGYM_PAD_ORDER[0] == 6, BLUE_TO_RLGYM_PAD_ORDER[15] == 0, BLUE_TO_RLGYM_PAD_ORDER[29] == 2.
    std::array<uint8_t, constants::MAX_BOOST_PADS> rsim_pads{};
    rsim_pads.fill(1);
    rsim_pads[0] = 0;
    rsim_pads[2] = 0;
    rsim_pads[6] = 0;
    DeviceBuffer<uint8_t> d_pads(constants::MAX_BOOST_PADS);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_pads.data(), rsim_pads.data(), constants::MAX_BOOST_PADS * sizeof(uint8_t),
        cudaMemcpyHostToDevice, env.stream()));
    env.sim_context().SetPadStateFromTensor(
        d_pads.data(), constants::MAX_BOOST_PADS, 1, nullptr,
        constants::MAX_BOOST_PADS, 1, 1, kEnvIdx);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));

    RocketSimVisConfig vis_cfg;
    vis_cfg.host = "127.0.0.1";
    vis_cfg.port = receiver.port();
    vis_cfg.send_boost_pads = true;
    vis_cfg.send_rotation = true;

    RocketSimVisSender sender(vis_cfg);
    VIS_TEST_CHECK(sender.is_open());
    sender.send_env(env, kEnvIdx);

    const std::string raw_json = receiver.recv_packet();
    const JsonValue root = JsonParser(raw_json).parse();
    VIS_TEST_CHECK(root.is_object());
    VIS_TEST_CHECK(root.at("gamemode").as_string() == "soccar");

    const JsonValue& ball_phys = root.at("ball_phys");
    check_vec3_array(ball_phys.at("pos"), 123.5, -456.25, 321.0);
    check_vec3_array(ball_phys.at("vel"), 10.0, -20.5, 30.25);
    check_vec3_array(ball_phys.at("ang_vel"), 0.5, -1.25, 2.0);
    check_vec3_array(ball_phys.at("forward"), 1.0, 0.0, 0.0);
    check_vec3_array(ball_phys.at("up"), 0.0, 0.0, 1.0);

    const auto& json_cars = root.at("cars").as_array();
    VIS_TEST_CHECK(json_cars.size() == 2);

    {
        const JsonValue& c0 = json_cars[0];
        VIS_TEST_CHECK(static_cast<int>(c0.at("team_num").as_number()) == 0);
        const JsonValue& p0 = c0.at("phys");
        check_vec3_array(p0.at("pos"), -1000.0, -2000.0, 17.5);
        check_vec3_array(p0.at("vel"), 400.0, 50.0, 0.0);
        check_vec3_array(p0.at("ang_vel"), 0.1, -0.2, 0.3);
        check_vec3_array(p0.at("forward"), 0.0, 1.0, 0.0);
        check_vec3_array(p0.at("up"), 0.0, 0.0, 1.0);
        VIS_TEST_CHECK_NEAR(c0.at("boost_amount").as_number(), 72.5, 1e-4);
        VIS_TEST_CHECK(c0.at("on_ground").as_bool() == false);
        VIS_TEST_CHECK(c0.at("is_demoed").as_bool() == true);
        VIS_TEST_CHECK(c0.at("has_flipped_or_double_jumped").as_bool() == true);
    }

    {
        const JsonValue& c1 = json_cars[1];
        VIS_TEST_CHECK(static_cast<int>(c1.at("team_num").as_number()) == 1);
        const JsonValue& p1 = c1.at("phys");
        check_vec3_array(p1.at("pos"), 1500.0, 2500.0, 80.0);
        check_vec3_array(p1.at("vel"), -300.0, -100.0, 25.0);
        check_vec3_array(p1.at("ang_vel"), -0.4, 0.8, -1.6);
        check_vec3_array(p1.at("forward"), 1.0, 0.0, 0.0);
        check_vec3_array(p1.at("up"), 0.0, 0.0, 1.0);
        VIS_TEST_CHECK_NEAR(c1.at("boost_amount").as_number(), 12.25, 1e-4);
        VIS_TEST_CHECK(c1.at("on_ground").as_bool() == true);
        VIS_TEST_CHECK(c1.at("is_demoed").as_bool() == false);
        VIS_TEST_CHECK(c1.at("has_flipped_or_double_jumped").as_bool() == true);
    }

    const auto& pad_states = root.at("boost_pad_states").as_array();
    VIS_TEST_CHECK(pad_states.size() == constants::MAX_BOOST_PADS);
    for (uint32_t p = 0; p < constants::MAX_BOOST_PADS; ++p) {
        const uint8_t rsim_idx = constants::BLUE_TO_RLGYM_PAD_ORDER[p];
        const bool expected_active = (rsim_pads[rsim_idx] != 0);
        VIS_TEST_CHECK(pad_states[p].is_bool());
        VIS_TEST_CHECK_MSG(
            pad_states[p].as_bool() == expected_active,
            "Mismatch at RLGym pad index " << p << " (RocketSim index "
            << static_cast<int>(rsim_idx) << ")");
    }
}

void test_optional_fields_and_sanitization() {
    LoopbackUdpReceiver receiver;

    GpuEnvSetConfig env_cfg;
    env_cfg.num_envs = 2;
    env_cfg.cars_per_env = 1;
    GpuEnvSet env(env_cfg);

    rocketsim_cuda::BallStatePOD ball{};
    ball.pos = rocketsim_cuda::Vec3(
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity());
    ball.quat = rocketsim_cuda::Quat(0.0f, 0.0f, 0.0f, 0.0f);
    env.sim_context().CopyBallStateToDevice(&ball, 0, 1);

    rocketsim_cuda::CarStatePOD car{};
    car.boost = std::numeric_limits<float>::quiet_NaN();
    env.sim_context().CopyCarStateToDevice(&car, 0, 1);

    RocketSimVisConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = receiver.port();
    cfg.send_boost_pads = false;
    cfg.send_rotation = false;

    RocketSimVisSender sender(cfg);
    sender.send_env(env, 0);

    const std::string raw_json = receiver.recv_packet();
    const JsonValue root = JsonParser(raw_json).parse();
    VIS_TEST_CHECK(!root.contains("boost_pad_states"));

    const JsonValue& ball_phys = root.at("ball_phys");
    VIS_TEST_CHECK(!ball_phys.contains("forward"));
    VIS_TEST_CHECK(!ball_phys.contains("up"));
    check_vec3_array(ball_phys.at("pos"), 0.0, 0.0, 0.0);

    const auto& cars = root.at("cars").as_array();
    VIS_TEST_CHECK(cars.size() == 1);
    VIS_TEST_CHECK(!cars[0].at("phys").contains("forward"));
    VIS_TEST_CHECK(!cars[0].at("phys").contains("up"));
    VIS_TEST_CHECK_NEAR(cars[0].at("boost_amount").as_number(), 0.0, 1e-6);

    // Also verify zero-norm quaternion fallback when send_rotation=true.
    RocketSimVisConfig rot_cfg = cfg;
    rot_cfg.send_rotation = true;
    RocketSimVisSender rot_sender(rot_cfg);
    const std::string rot_json = rot_sender.build_env_json(env, 0);
    const JsonValue rot_root = JsonParser(rot_json).parse();
    check_vec3_array(rot_root.at("ball_phys").at("forward"), 1.0, 0.0, 0.0);
    check_vec3_array(rot_root.at("ball_phys").at("up"), 0.0, 0.0, 1.0);
}

void test_out_of_range_throws() {
    GpuEnvSetConfig env_cfg;
    env_cfg.num_envs = 2;
    env_cfg.cars_per_env = 2;
    GpuEnvSet env(env_cfg);

    RocketSimVisSender sender;
    bool threw_build = false;
    try {
        (void)sender.build_env_json(env, 2);
    } catch (const std::out_of_range&) {
        threw_build = true;
    }
    VIS_TEST_CHECK(threw_build);

    bool threw_send = false;
    try {
        sender.send_env(env, 99);
    } catch (const std::out_of_range&) {
        threw_send = true;
    }
    VIS_TEST_CHECK(threw_send);
}

} // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };

    const TestCase tests[] = {
        {"loopback_udp_and_schema", &test_loopback_udp_and_schema},
        {"optional_fields_and_sanitization", &test_optional_fields_and_sanitization},
        {"out_of_range_throws", &test_out_of_range_throws},
    };

    try {
        for (const auto& tc : tests) {
            std::cout << "[RUN ] " << tc.name << '\n';
            tc.fn();
            std::cout << "[PASS] " << tc.name << '\n';
        }
        std::cout << "All 3 RocketSimVis sender tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
