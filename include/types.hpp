#pragma once
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <random>
#include <iostream>
#include <fstream>
#include <sstream>

// ─── Constants ────────────────────────────────────────────────────────────────
namespace Constants {
    constexpr double MAX_ACCEL        = 4.0;   // m/s²  (hard safety cap)
    constexpr double MAX_BRAKE        = 8.0;   // m/s²  deceleration
    constexpr double MAX_SPEED        = 55.0;  // m/s   (~200 km/h)
    constexpr double DT               = 0.05;  // seconds per simulation step
    constexpr double HARD_PRESS_THRESH = 0.85; // pedal fraction that bypasses AI
    constexpr double SENSOR_VALID_MIN = -0.01;
    constexpr double SENSOR_VALID_MAX = 1.01;
}

// ─── Drive Modes ──────────────────────────────────────────────────────────────
enum class DriveMode { NORMAL, SPORT, RAW };

inline std::string modeToString(DriveMode m) {
    switch(m) {
        case DriveMode::NORMAL: return "NORMAL";
        case DriveMode::SPORT:  return "SPORT";
        case DriveMode::RAW:    return "RAW";
    }
    return "UNKNOWN";
}

// ─── Sensor Input ─────────────────────────────────────────────────────────────
struct SensorInput {
    double pedal_accel;   // 0.0 – 1.0
    double pedal_brake;   // 0.0 – 1.0
    double speed;         // m/s
    double road_slope;    // radians (0 = flat)
    double timestamp;     // seconds

    bool isValid() const {
        return pedal_accel >= Constants::SENSOR_VALID_MIN &&
               pedal_accel <= Constants::SENSOR_VALID_MAX &&
               pedal_brake >= Constants::SENSOR_VALID_MIN &&
               pedal_brake <= Constants::SENSOR_VALID_MAX &&
               speed       >= 0.0 &&
               speed       <= Constants::MAX_SPEED + 5.0;
    }
};

// ─── Control Output ───────────────────────────────────────────────────────────
struct ControlOutput {
    double acceleration;  // m/s²  (+ve = accelerate, -ve = brake)
    bool   ai_active;
    bool   safety_clamped;
    std::string mode;
};

// ─── Telemetry Record ─────────────────────────────────────────────────────────
struct TelemetryRecord {
    double time;
    double raw_pedal;
    double ai_smoothed;
    double final_output;
    double speed;
    bool   ai_active;
    bool   clamped;
    std::string mode;
};
