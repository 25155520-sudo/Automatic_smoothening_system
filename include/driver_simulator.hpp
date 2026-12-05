#pragma once
#include "types.hpp"

// ─────────────────────────────────────────────────────────────────────────────
//  DriverSimulator
//  Generates realistic (and optionally jerky) pedal time-series.
//  Also supports injecting sensor attacks (cybersecurity demo).
// ─────────────────────────────────────────────────────────────────────────────
class DriverSimulator {
public:
    enum class Profile {
        SMOOTH,       // well-behaved driver
        JERKY,        // aggressive, inconsistent
        HIGHWAY,      // sustained high-speed cruise with mild variation
        STOP_GO,      // city: repeated brake-accel cycles
        ATTACK        // malicious sensor injection
    };

    struct Scenario {
        std::vector<SensorInput> inputs;
        std::vector<double>      smooth_targets; // what a perfect driver would produce
        std::string              name;
    };

    Scenario generate(Profile p, double duration_sec, double dt = Constants::DT) {
        Scenario s;
        s.name = profileName(p);
        int N   = static_cast<int>(duration_sec / dt);

        std::mt19937 rng(1234);
        std::normal_distribution<double> noise(0.0, 1.0);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        double speed = 5.0;
        double pedal = 0.0;

        for (int i = 0; i < N; ++i) {
            double t = i * dt;
            SensorInput si{};
            si.timestamp = t;
            si.road_slope = 0.0;

            double target_pedal = 0.0;

            switch(p) {
            case Profile::SMOOTH:
                // Gentle sinusoidal pattern
                target_pedal = 0.4 + 0.2 * std::sin(t * 0.4);
                pedal = 0.85 * pedal + 0.15 * target_pedal;
                si.pedal_accel = std::max(0.0, std::min(1.0, pedal));
                si.pedal_brake = 0.0;
                break;

            case Profile::JERKY: {
                // Smooth underlying intent + random spikes + occasional panic brake
                double intent = 0.4 + 0.25 * std::sin(t * 0.3);
                double spike  = (uni(rng) < 0.08) ? 0.5 * uni(rng) : 0.0;
                double jitter = 0.07 * noise(rng);
                target_pedal  = intent + spike + jitter;
                pedal = std::max(0.0, std::min(1.0, target_pedal));
                double panic_brake = (uni(rng) < 0.04) ? 0.6 * uni(rng) : 0.0;
                si.pedal_accel = std::max(0.0, std::min(1.0, pedal - panic_brake));
                si.pedal_brake = std::max(0.0, std::min(1.0, panic_brake));
                break;
            }

            case Profile::HIGHWAY:
                // Cruise control style with micro-corrections
                target_pedal = 0.55 + 0.05 * std::sin(t * 0.15) + 0.02 * noise(rng);
                pedal = 0.9 * pedal + 0.1 * target_pedal;
                si.pedal_accel = std::max(0.0, std::min(1.0, pedal));
                si.pedal_brake = 0.0;
                break;

            case Profile::STOP_GO: {
                // Repeated cycles of acceleration then braking
                double phase = std::fmod(t, 12.0); // 12s cycle
                double accel_p = 0.0, brake_p = 0.0;
                if (phase < 4.0)       accel_p = 0.6 + 0.1 * noise(rng); // accelerate
                else if (phase < 5.0)  accel_p = std::max(0.0, 0.6 - (phase-4.0)*0.5); // ease off
                else if (phase < 7.0)  brake_p = 0.5 + 0.1 * noise(rng); // brake
                else                   brake_p = 0.0; // stopped/coasting
                si.pedal_accel = std::max(0.0, std::min(1.0, accel_p));
                si.pedal_brake = std::max(0.0, std::min(1.0, brake_p));
                break;
            }

            case Profile::ATTACK: {
                // Normal driving with injected sensor spikes (cyber attack)
                target_pedal = 0.4 + 0.2 * std::sin(t * 0.4);
                pedal = 0.85 * pedal + 0.15 * target_pedal;
                double attacked = pedal;
                // Inject out-of-range / NaN-inducing values at random moments
                if (uni(rng) < 0.05) attacked = 1.5 + uni(rng); // > 1.0 = invalid
                if (uni(rng) < 0.03) attacked = -0.5;            // negative = invalid
                si.pedal_accel = attacked;
                si.pedal_brake = 0.0;
                break;
            }
            }

            // Update simulated speed (simple integration)
            double net = si.pedal_accel * 3.0 - si.pedal_brake * 6.0;
            speed = std::max(0.0, std::min(Constants::MAX_SPEED, speed + net * dt));
            si.speed = speed;

            // Smooth target = what an ideal smooth driver would have done
            double smooth_pedal = 0.4 + 0.2 * std::sin(t * 0.3);
            s.smooth_targets.push_back(smooth_pedal * Constants::MAX_ACCEL *
                                       (1.0 - 0.5 * speed / Constants::MAX_SPEED));
            s.inputs.push_back(si);
        }
        return s;
    }

private:
    static std::string profileName(Profile p) {
        switch(p) {
            case Profile::SMOOTH:  return "Smooth Driver";
            case Profile::JERKY:   return "Jerky Driver";
            case Profile::HIGHWAY: return "Highway Cruise";
            case Profile::STOP_GO: return "Stop-and-Go City";
            case Profile::ATTACK:  return "Sensor Attack";
        }
        return "Unknown";
    }
};
