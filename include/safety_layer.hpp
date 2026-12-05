#pragma once
#include "types.hpp"

// ─────────────────────────────────────────────────────────────────────────────
//  SafetyLayer
//  NON-NEGOTIABLE: always runs last.
//  1. Hard clamps on acceleration / braking
//  2. Emergency override: if driver slams pedal → bypass AI instantly
//  3. Sensor validity gate
// ─────────────────────────────────────────────────────────────────────────────
class SafetyLayer {
public:
    // Returns {clamped_value, was_clamped}
    std::pair<double, bool> clamp(double value, double speed) const {
        double lo = -Constants::MAX_BRAKE;
        double hi =  Constants::MAX_ACCEL;

        // Additional: no acceleration if speed at limit
        if (speed >= Constants::MAX_SPEED) hi = 0.0;

        bool clamped = (value < lo || value > hi);
        return {std::max(lo, std::min(hi, value)), clamped};
    }

    // Returns true if driver is pressing hard → AI must be bypassed
    bool isEmergencyOverride(double pedal_accel, double pedal_brake) const {
        return pedal_accel >= Constants::HARD_PRESS_THRESH ||
               pedal_brake >= Constants::HARD_PRESS_THRESH;
    }

    // Returns true if sensor data looks valid / not spoofed
    bool isSensorHealthy(const SensorInput& s) const {
        return s.isValid();
    }
};
