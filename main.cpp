#include "include/types.hpp"
#include "include/deterministic_model.hpp"
#include "include/neural_model.hpp"
#include "include/safety_layer.hpp"
#include "include/hybrid_controller.hpp"
#include "include/driver_simulator.hpp"
#include "include/metrics.hpp"
#include "include/telemetry_logger.hpp"
#include <thread>
#include <chrono>

// ─────────────────────────────────────────────────────────────────────────────
//  Run one scenario end-to-end
// ─────────────────────────────────────────────────────────────────────────────
std::vector<TelemetryRecord> runScenario(
    HybridController& ctrl,
    const DriverSimulator::Scenario& scenario,
    DriveMode mode)
{
    ctrl.restoreMode(mode);
    std::vector<TelemetryRecord> telemetry;
    double prev_pedal = -1.0;

    for (size_t i = 0; i < scenario.inputs.size(); ++i) {
        const auto& s = scenario.inputs[i];

        // Raw deterministic output (for comparison)
        DeterministicModel det;
        double raw = det.compute(
            std::max(0.0, std::min(1.0, s.pedal_accel)),
            std::max(0.0, std::min(1.0, s.pedal_brake)),
            s.speed);

        // Full pipeline
        ControlOutput out = ctrl.process(s, prev_pedal);

        // AI-only intermediate (before safety clamp, for visualization)
        double ai_val = out.ai_active ?
            (raw + ctrl.ode().forward(s.pedal_accel, s.pedal_brake, s.speed, raw)) :
            raw;

        TelemetryRecord rec{};
        rec.time         = s.timestamp;
        rec.raw_pedal    = raw;
        rec.ai_smoothed  = ai_val;
        rec.final_output = out.acceleration;
        rec.speed        = s.speed;
        rec.ai_active    = out.ai_active;
        rec.clamped      = out.safety_clamped;
        rec.mode         = out.mode;
        telemetry.push_back(rec);

        prev_pedal = s.pedal_accel;
    }
    return telemetry;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Training loop
// ─────────────────────────────────────────────────────────────────────────────
void trainController(HybridController& ctrl,
                     const DriverSimulator::Scenario& scenario) {
    std::cout << "\n[TRAINING] Starting on scenario: " << scenario.name << "\n";
    int epochs = 60;
    int batch  = 50;

    for (int ep = 0; ep < epochs; ++ep) {
        double epoch_loss = 0.0;
        int batches = 0;
        for (size_t start = 0; start + (size_t)batch < scenario.inputs.size();
             start += batch, ++batches) {
            std::vector<SensorInput> batch_in(
                scenario.inputs.begin() + start,
                scenario.inputs.begin() + start + batch);
            std::vector<double> batch_tgt(
                scenario.smooth_targets.begin() + start,
                scenario.smooth_targets.begin() + start + batch);
            ctrl.trainBatch(batch_in, batch_tgt);
            epoch_loss += ctrl.lastTrainingLoss();
        }
        if (ep % 10 == 0)
            printf("  Epoch %3d | Loss: %.6f\n", ep, epoch_loss / std::max(1, batches));
    }
    std::cout << "[TRAINING] Done.\n";
}

// ─────────────────────────────────────────────────────────────────────────────
//  Cybersecurity / Fail-safe demo
// ─────────────────────────────────────────────────────────────────────────────
void runAttackDemo(HybridController& ctrl,
                   const DriverSimulator::Scenario& attack_scenario,
                   const std::string& csv_path) {
    std::cout << "\n[SECURITY] Running sensor attack scenario...\n";
    auto records = runScenario(ctrl, attack_scenario, DriveMode::NORMAL);

    int blocked = 0, total = 0;
    for (const auto& r : records) {
        ++total;
        if (!r.ai_active) ++blocked;
    }
    printf("[SECURITY] Attack frames blocked/fallback: %d / %d (%.1f%%)\n",
           blocked, total, 100.0 * blocked / std::max(1, total));

    TelemetryLogger log(csv_path);
    log.write(records, attack_scenario.name);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Live JSON writer (for dashboard polling)
// ─────────────────────────────────────────────────────────────────────────────
void writeLiveJSON(const TelemetryRecord& r) {
    std::ofstream f("data/live.json");
    f << "{\n";
    f << "  \"time\": "         << r.time         << ",\n";
    f << "  \"raw_pedal\": "    << r.raw_pedal     << ",\n";
    f << "  \"ai_smoothed\": "  << r.ai_smoothed   << ",\n";
    f << "  \"final_output\": " << r.final_output  << ",\n";
    f << "  \"speed\": "        << r.speed         << ",\n";
    f << "  \"ai_active\": "    << (r.ai_active ? "true" : "false") << ",\n";
    f << "  \"clamped\": "      << (r.clamped  ? "true" : "false") << ",\n";
    f << "  \"mode\": \""       << r.mode          << "\"\n";
    f << "}\n";
}

// ─────────────────────────────────────────────────────────────────────────────
//  main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout << "==========================================================\n";
    std::cout << "  AI-Assisted Pedal Interpretation System\n";
    std::cout << "  Hybrid Neural ODE + Residual Control (C++)\n";
    std::cout << "==========================================================\n";

    DriverSimulator sim;
    MetricsEvaluator eval;

    // ── Step 1: Generate scenarios ─────────────────────────────────────────
    auto jerky   = sim.generate(DriverSimulator::Profile::JERKY,   60.0);
    auto smooth  = sim.generate(DriverSimulator::Profile::SMOOTH,   60.0);
    auto stopgo  = sim.generate(DriverSimulator::Profile::STOP_GO,  60.0);
    auto highway = sim.generate(DriverSimulator::Profile::HIGHWAY,  60.0);
    auto attack  = sim.generate(DriverSimulator::Profile::ATTACK,   30.0);

    // ── Step 2: Train on jerky driver data ────────────────────────────────
    HybridController ctrl;
    trainController(ctrl, jerky);

    // ── Step 3: Run all scenarios, collect telemetry ───────────────────────
    // Write CSV header first
    {
        std::ofstream f("data/telemetry.csv");
        if (!f) {
            std::cerr << "[ERROR] Cannot create data/telemetry.csv\n";
            std::cerr << "        Make sure the 'data' folder exists inside pedal_ai/\n";
            std::cerr << "        Run:  mkdir data\n";
            return 1;
        }
        f << "time,raw_pedal,ai_smoothed,final_output,speed,ai_active,clamped,mode,scenario\n";
    }

    TelemetryLogger logger("data/telemetry.csv");

    ctrl.restoreMode(DriveMode::NORMAL);
    double prev_pedal = -1.0;
    std::cout << "[LIVE] Running... Ctrl+C to stop.\n";

    while (true) {
        // Pull latest sensor input from a file the dashboard writes
        // (or just simulate continuously)
        auto sc = sim.generate(DriverSimulator::Profile::JERKY, 0.05); // one frame
        if (!sc.inputs.empty()) {
            ControlOutput out = ctrl.process(sc.inputs[0], prev_pedal);
            TelemetryRecord rec{};
            rec.time         = sc.inputs[0].timestamp;
            rec.raw_pedal    = sc.inputs[0].pedal_accel;
            rec.ai_smoothed  = out.acceleration;
            rec.final_output = out.acceleration;
            rec.speed        = sc.inputs[0].speed;
            rec.ai_active    = out.ai_active;
            rec.clamped      = out.safety_clamped;
            rec.mode         = out.mode;
            writeLiveJSON(rec);
            prev_pedal = sc.inputs[0].pedal_accel;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::vector<Metrics> all_metrics;

    // ── Step 4: Cyber security demo ───────────────────────────────────────
    {
        std::ofstream f("data/attack_telemetry.csv");
        f << "time,raw_pedal,ai_smoothed,final_output,speed,ai_active,clamped,mode,scenario\n";
    }
    runAttackDemo(ctrl, attack, "data/attack_telemetry.csv");

    // ── Step 5: Summary table ─────────────────────────────────────────────
    std::cout << "\n\nSCENARIO SMOOTHNESS SUMMARY\n";
    std::cout << "------------------------------------------------------------\n";
    printf("%-28s  %8s  %8s  %7s  %6s\n",
           "Scenario", "Var(raw)", "Var(smo)", "Gain%", "Viol.");
    std::cout << "------------------------------------------------------------\n";
    for (const auto& m : all_metrics) {
        std::string name = m.scenario;
        if (name.size() > 28) name = name.substr(0, 28);
        printf("%-28s  %8.4f  %8.4f  %6.1f%%  %6d\n",
               name.c_str(), m.variance_raw, m.variance_smoothed,
               m.smoothness_gain_pct, m.safety_violations);
    }
    std::cout << "------------------------------------------------------------\n";

    std::cout << "\n[OK] Telemetry written to data/telemetry.csv\n";
    std::cout << "[OK] Run:  python plot.py\n\n";
    return 0;
}
