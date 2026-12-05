#pragma once
#include "types.hpp"
#include "deterministic_model.hpp"
#include "neural_model.hpp"
#include "safety_layer.hpp"

// ─────────────────────────────────────────────────────────────────────────────
//  HybridController
//  Full pipeline:
//    Pedal Input
//      ↓ DeterministicModel     (safe physics baseline)
//      ↓ NeuralODE              (smooth dynamics)
//      ↓ ResidualSmoother       (fine-tune per driver)
//      ↓ SafetyLayer            (hard clamp + emergency override)
//      → Final Acceleration
// ─────────────────────────────────────────────────────────────────────────────
class HybridController {
public:
    DriveMode mode = DriveMode::NORMAL;

    HybridController() = default;

    // Process one sensor frame, return control output
    ControlOutput process(const SensorInput& s, double prev_pedal = -1.0) {
        ControlOutput out{};
        out.mode       = modeToString(mode);
        out.ai_active  = false;
        out.safety_clamped = false;

        // ── 1. Sensor validation (cyber-security gate) ─────────────────────
        if (!safety_.isSensorHealthy(s)) {
            // Sensor invalid / attack detected → deterministic fallback

            // Sanitise each channel independently so one bad reading neither
            // creates a demand nor discards a valid input on another channel:
            //   - accelerator: if its own reading is valid, use it attenuated
            //                  (x0.5); if it is out of range, treat as no demand.
            //   - brake:       if its own reading is valid, honour it in full;
            //                  if it is out of range, treat as no demand.
            //   - speed:       finite out-of-range values are bounded; a non-finite
            //                  speed gives no throttle at all (unknown state).
            // NaN/Inf readings fail pedalOk(), so they count as "no demand".
            auto pedalOk = [](double v) {
                return std::isfinite(v) &&
                       v >= Constants::SENSOR_VALID_MIN &&
                       v <= Constants::SENSOR_VALID_MAX;
            };
            const bool   speed_ok  = std::isfinite(s.speed);
            const double accel_cmd = (pedalOk(s.pedal_accel) && speed_ok)
                ? std::max(0.0, std::min(1.0, s.pedal_accel * 0.5)) : 0.0;
            const double brake_cmd = pedalOk(s.pedal_brake)
                ? std::max(0.0, std::min(1.0, s.pedal_brake)) : 0.0;
            const double speed_in  = speed_ok
                ? std::max(0.0, std::min(Constants::MAX_SPEED, s.speed)) : 0.0;
            double base = det_.compute(accel_cmd, brake_cmd, speed_in);
            auto [clamped, was] = safety_.clamp(base, speed_in);
            out.acceleration   = clamped;
            out.safety_clamped = was;
            out.ai_active      = false;
            return out;
        }

        // ── 2. Deterministic baseline ──────────────────────────────────────
        double base_accel = det_.compute(s.pedal_accel, s.pedal_brake, s.speed);

        // ── 3. Emergency override check ────────────────────────────────────
        bool emergency = safety_.isEmergencyOverride(s.pedal_accel, s.pedal_brake);
        if (emergency || mode == DriveMode::RAW) {
            auto [clamped, was] = safety_.clamp(base_accel, s.speed);
            out.acceleration   = clamped;
            out.safety_clamped = was;
            out.ai_active      = false;
            return out;
        }

        // ── 4. AI smoothing (NORMAL / SPORT modes) ─────────────────────────
        double smoothing_scale = (mode == DriveMode::NORMAL) ? 1.0 : 0.4;

        double pedal_rate = 0.0;
        if (prev_pedal >= 0.0)
            pedal_rate = (s.pedal_accel - prev_pedal) / Constants::DT;

        // Neural ODE correction
        double ode_correction = ode_.forward(
            s.pedal_accel, s.pedal_brake, s.speed, base_accel);

        // Residual smoothing correction
        double residual_correction = res_.forward(pedal_rate, s.speed, ode_correction);

        // Combine: Final = Base + AI_correction (residual architecture)
        double ai_output = base_accel +
                           smoothing_scale * ode_correction +
                           smoothing_scale * residual_correction;

        out.ai_active = true;

        // ── 5. Safety clamp (ALWAYS last) ──────────────────────────────────
        auto [final_val, was_clamped] = safety_.clamp(ai_output, s.speed);
        out.acceleration   = final_val;
        out.safety_clamped = was_clamped;

        return out;
    }

    // ── Training ─────────────────────────────────────────────────────────────
    // Feed a batch of (input, smooth_target) pairs to update the networks
    void trainBatch(const std::vector<SensorInput>& inputs,
                    const std::vector<double>& targets) {
        double total_loss = 0.0;
                for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& s  = inputs[i];
            double target   = targets[i];
            double base_a   = det_.compute(s.pedal_accel, s.pedal_brake, s.speed);
            double correction_needed = target - base_a;

            // Train ODE to produce ~80% of the correction
            total_loss += ode_.trainStep(
                s.pedal_accel, s.pedal_brake, s.speed,
                base_a, correction_needed * 0.8);

            // Train Residual for the remaining ~20%
            double pedal_rate = (i > 0)
                ? (s.pedal_accel - inputs[i-1].pedal_accel) / Constants::DT
                : 0.0;
            double ode_correction = ode_.forward(
                s.pedal_accel, s.pedal_brake, s.speed, base_a);
            double residual_needed = correction_needed * 0.2 - ode_correction * 0.2;
            res_.trainStep(pedal_rate, s.speed, ode_correction, residual_needed);
        }

        ode_.applyGradients();
        last_training_loss_ = total_loss / (double)std::max((size_t)1, inputs.size());
    }

    double lastTrainingLoss() const { return last_training_loss_; }

    // ── Fail-safe: manually force deterministic mode ──────────────────────
    void triggerFailsafe() { mode = DriveMode::RAW; }
    void restoreMode(DriveMode m) { mode = m; }

    NeuralODE&       ode()  { return ode_; }
    ResidualSmoother& res() { return res_; }

private:
    DeterministicModel det_;
    NeuralODE          ode_;
    ResidualSmoother   res_;
    SafetyLayer        safety_;
    double             last_training_loss_ = 0.0;
};