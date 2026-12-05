#pragma once
#include "types.hpp"

// ─────────────────────────────────────────────────────────────────────────────
//  DeterministicModel
//  Pure physics: pedal → acceleration, no AI involved.
//  This is ALWAYS computed — the AI can only ADD a small correction on top.
// ─────────────────────────────────────────────────────────────────────────────
class DeterministicModel {
public:
    // Compute base acceleration from pedal position + current speed
    // Uses a simple nonlinear map (high speed → less gain, mimics real drivetrains)
    double computeBaseAccel(double pedal_fraction, double speed) const {
        // Torque curve: high pedal at low speed = strong pull; tapers off at high speed
        double speed_factor  = 1.0 - 0.6 * (speed / Constants::MAX_SPEED);
        speed_factor         = std::max(speed_factor, 0.15);
        double raw_accel     = pedal_fraction * Constants::MAX_ACCEL * speed_factor;
        return raw_accel;
    }

    // Compute base braking deceleration
    double computeBaseBrake(double brake_fraction, double speed) const {
        // Brake effectiveness increases slightly at higher speeds (ABS-like)
        double speed_factor = 0.8 + 0.2 * (speed / Constants::MAX_SPEED);
        return brake_fraction * Constants::MAX_BRAKE * speed_factor;
    }

    // Net signed output (+accel, -brake)
    double compute(double pedal_accel, double pedal_brake, double speed) const {
        double a = computeBaseAccel(pedal_accel, speed);
        double b = computeBaseBrake(pedal_brake, speed);
        return a - b;
    }
};
