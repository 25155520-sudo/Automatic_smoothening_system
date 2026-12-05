// tests.cpp — verification harness for the Pedal-AI hybrid controller.
// Uses the existing headers unchanged. Build:  g++ -std=c++17 -O2 -Wall -Wextra -Iinclude -o pedal_tests tests.cpp
//
// Usage:  pedal_tests <scenarios|modes|attack|fallback|emergency|property|all> [N]
#include "include/types.hpp"
#include "include/deterministic_model.hpp"
#include "include/neural_model.hpp"
#include "include/safety_layer.hpp"
#include "include/hybrid_controller.hpp"
#include "include/driver_simulator.hpp"
#include "include/metrics.hpp"
#include "include/telemetry_logger.hpp"
#include <filesystem>
#include <limits>
#include <cstdio>

using Scn = DriverSimulator::Scenario;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

// ── same pipeline as main.cpp::runScenario (copied so main.cpp stays untouched) ──
static std::vector<TelemetryRecord> runScenario(HybridController& ctrl, const Scn& sc, DriveMode mode) {
    ctrl.restoreMode(mode);
    std::vector<TelemetryRecord> tel;
    double prev = -1.0;
    DeterministicModel det;
    for (const auto& s : sc.inputs) {
        double raw = det.compute(std::max(0.0, std::min(1.0, s.pedal_accel)),
                                 std::max(0.0, std::min(1.0, s.pedal_brake)), s.speed);
        ControlOutput out = ctrl.process(s, prev);
        double ai_val = out.ai_active ? raw + ctrl.ode().forward(s.pedal_accel, s.pedal_brake, s.speed, raw) : raw;
        TelemetryRecord r{};
        r.time = s.timestamp; r.raw_pedal = raw; r.ai_smoothed = ai_val;
        r.final_output = out.acceleration; r.speed = s.speed;
        r.ai_active = out.ai_active; r.clamped = out.safety_clamped; r.mode = out.mode;
        tel.push_back(r);
        prev = s.pedal_accel;
    }
    return tel;
}

static void train(HybridController& ctrl, const Scn& sc) {
    const int epochs = 60, batch = 50;
    for (int ep = 0; ep < epochs; ++ep)
        for (size_t st = 0; st + batch < sc.inputs.size(); st += batch) {
            std::vector<SensorInput> bi(sc.inputs.begin() + st, sc.inputs.begin() + st + batch);
            std::vector<double> bt(sc.smooth_targets.begin() + st, sc.smooth_targets.begin() + st + batch);
            ctrl.trainBatch(bi, bt);
        }
}

static void bounds(const std::vector<TelemetryRecord>& t, double& mn, double& mx) {
    mn = 1e9; mx = -1e9;
    for (auto& r : t) { mn = std::min(mn, r.final_output); mx = std::max(mx, r.final_output); }
}

// ════════════════════ 1. Five scenarios + results table ════════════════════
static void testScenarios(HybridController& ctrl, DriverSimulator& sim, MetricsEvaluator& ev, bool writeCsv) {
    std::printf("\n=== TEST 1: five scenarios (NORMAL mode) ===\n");
    struct Row { std::string label; Scn sc; DriveMode m; };
    std::vector<Row> rows = {
        {"Smooth Driver [NORMAL]",     sim.generate(DriverSimulator::Profile::SMOOTH, 60), DriveMode::NORMAL},
        {"Jerky Driver [NORMAL]",      sim.generate(DriverSimulator::Profile::JERKY, 60),  DriveMode::NORMAL},
        {"Jerky Driver [SPORT]",       sim.generate(DriverSimulator::Profile::JERKY, 60),  DriveMode::SPORT},
        {"Jerky Driver [RAW]",         sim.generate(DriverSimulator::Profile::JERKY, 60),  DriveMode::RAW},
        {"Stop-and-Go City [NORMAL]",  sim.generate(DriverSimulator::Profile::STOP_GO, 60),DriveMode::NORMAL},
        {"Highway Cruise [NORMAL]",    sim.generate(DriverSimulator::Profile::HIGHWAY, 60),DriveMode::NORMAL},
        {"Sensor Attack [NORMAL]",     sim.generate(DriverSimulator::Profile::ATTACK, 30), DriveMode::NORMAL},
    };
    if (writeCsv) {
        std::filesystem::create_directories("data");
        std::ofstream f("data/telemetry.csv");
        f << "time,raw_pedal,ai_smoothed,final_output,speed,ai_active,clamped,mode,scenario\n";
    }
    TelemetryLogger log("data/telemetry.csv");
    std::printf("%-28s %9s %9s %8s %7s %9s %8s %8s\n", "Scenario", "Var(raw)", "Var(out)", "Gain%",
                "Clamps", "AI-frames", "min m/s2", "max m/s2");
    for (auto& r : rows) {
        auto t = runScenario(ctrl, r.sc, r.m);
        Metrics m = ev.evaluate(t, r.label);
        int ai = 0; for (auto& x : t) ai += x.ai_active;
        double mn, mx; bounds(t, mn, mx);
        std::printf("%-28s %9.4f %9.4f %7.1f%% %7d %9d %8.2f %8.2f\n", r.label.c_str(),
                    m.variance_raw, m.variance_smoothed, m.smoothness_gain_pct, m.safety_violations, ai, mn, mx);
        check(mn >= -Constants::MAX_BRAKE - 1e-9 && mx <= Constants::MAX_ACCEL + 1e-9,
              r.label + ": output within [-8, +4]");
        if (writeCsv && r.label.rfind("Sensor Attack", 0) != 0) log.append(t, r.label);
    }
    if (writeCsv) std::printf("  -> wrote data/telemetry.csv (used by plot.py)\n");
}

// ════════════════════ 2. Mode comparison: same input ════════════════════
static void testModes(HybridController& ctrl, DriverSimulator& sim, MetricsEvaluator& ev) {
    std::printf("\n=== TEST 2: Normal vs Sport vs Raw (identical Jerky input) ===\n");
    Scn sc = sim.generate(DriverSimulator::Profile::JERKY, 60);
    auto n = runScenario(ctrl, sc, DriveMode::NORMAL);
    auto s = runScenario(ctrl, sc, DriveMode::SPORT);
    auto r = runScenario(ctrl, sc, DriveMode::RAW);
    Metrics mn = ev.evaluate(n, "NORMAL"), ms = ev.evaluate(s, "SPORT"), mr = ev.evaluate(r, "RAW");
    std::printf("%-8s %10s %10s %8s %10s\n", "Mode", "Var(raw)", "Var(out)", "Gain%", "AI-frames");
    auto aiN = [](const std::vector<TelemetryRecord>& t){ int c=0; for(auto&x:t) c+=x.ai_active; return c; };
    std::printf("%-8s %10.4f %10.4f %7.1f%% %10d\n", "NORMAL", mn.variance_raw, mn.variance_smoothed, mn.smoothness_gain_pct, aiN(n));
    std::printf("%-8s %10.4f %10.4f %7.1f%% %10d\n", "SPORT",  ms.variance_raw, ms.variance_smoothed, ms.smoothness_gain_pct, aiN(s));
    std::printf("%-8s %10.4f %10.4f %7.1f%% %10d\n", "RAW",    mr.variance_raw, mr.variance_smoothed, mr.smoothness_gain_pct, aiN(r));

    bool rawIsDet = true;
    for (auto& x : r) {
        double want = SafetyLayer().clamp(x.raw_pedal, x.speed).first;   // includes the speed-limit clamp
        if (std::fabs(want - x.final_output) > 1e-12 || x.ai_active) rawIsDet = false;
    }
    check(rawIsDet, "RAW: output == clamped deterministic baseline, AI never active");
    check(aiN(n) > 0 && aiN(s) > 0, "NORMAL and SPORT both use the AI");
    // SPORT should deviate from the baseline less than NORMAL (scale 0.4 vs 1.0)
    double dN = 0, dS = 0;
    for (size_t i = 0; i < n.size(); ++i) {
        if (n[i].ai_active) dN += std::fabs(n[i].final_output - n[i].raw_pedal);
        if (s[i].ai_active) dS += std::fabs(s[i].final_output - s[i].raw_pedal);
    }
    std::printf("  mean |output - baseline|: NORMAL=%.4f  SPORT=%.4f\n", dN / n.size(), dS / s.size());
    check(dS < dN, "SPORT deviates less from the baseline than NORMAL (less AI intervention)");
}

// ════════════════════ 3. Sensor attack / fail-safe ════════════════════
static void testAttack(HybridController& ctrl, DriverSimulator& sim) {
    std::printf("\n=== TEST 3: sensor attack -> fail-safe ===\n");
    Scn sc = sim.generate(DriverSimulator::Profile::ATTACK, 30);
    auto t = runScenario(ctrl, sc, DriveMode::NORMAL);
    int invalid = 0, failsafe = 0, missed = 0, violations = 0, clampEvents = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        bool bad = !sc.inputs[i].isValid();
        invalid += bad;
        if (bad && !t[i].ai_active) ++failsafe;
        if (bad && t[i].ai_active) ++missed;
        if (t[i].final_output > Constants::MAX_ACCEL + 1e-9 || t[i].final_output < -Constants::MAX_BRAKE - 1e-9) ++violations;
        clampEvents += t[i].clamped;
    }
    std::printf("  frames=%zu  invalid(attacked)=%d  fail-safe engaged=%d  missed=%d  limit violations=%d  clamp events=%d\n",
                t.size(), invalid, failsafe, missed, violations, clampEvents);
    check(invalid > 0, "attack scenario actually contains invalid frames");
    check(failsafe == invalid && missed == 0, "fail-safe (AI off) engaged on every invalid frame");
    check(violations == 0, "no output outside [-8, +4] m/s2");
    check(clampEvents == 0, "no clamp events needed (fallback stays inside limits on its own)");
    std::filesystem::create_directories("data");
    TelemetryLogger("data/attack_telemetry.csv").write(t, "Sensor Attack");
    std::printf("  -> wrote data/attack_telemetry.csv\n");
}

// ════════════════════ 3b. Fallback keeps valid channels ════════════════════
static void testFallbackChannels(HybridController& ctrl) {
    std::printf("\n=== TEST 3b: fallback handles each sensor channel independently ===\n");
    ctrl.restoreMode(DriveMode::NORMAL);
    SensorInput s{}; s.speed = 20.0;

    // Accelerator reading invalid (spoofed high) while driver brakes with a valid brake reading
    s.pedal_accel = 3.7; s.pedal_brake = 0.6;
    ControlOutput o = ctrl.process(s, 0.0);
    check(!o.ai_active && o.acceleration < -2.0, "invalid accel + valid brake -> braking is honoured, no throttle");

    // Accelerator invalid, no braking -> no throttle from a spoofed reading
    s.pedal_accel = 3.7; s.pedal_brake = 0.0;
    o = ctrl.process(s, 0.0);
    check(!o.ai_active && std::fabs(o.acceleration) < 1e-9, "invalid accel alone -> no acceleration demand");

    // Brake invalid, accelerator valid -> brake ignored, accel attenuated (<= half of full-pedal output)
    s.pedal_accel = 0.8; s.pedal_brake = 2.0;
    o = ctrl.process(s, 0.0);
    DeterministicModel det;
    check(!o.ai_active && o.acceleration >= 0.0 && o.acceleration <= det.compute(0.8, 0.0, 20.0) * 0.5 + 1e-9,
          "invalid brake + valid accel -> attenuated acceleration only");

    // Valid frame afterwards -> AI resumes (no latching)
    s.pedal_accel = 0.4; s.pedal_brake = 0.0;
    o = ctrl.process(s, 0.4);
    check(o.ai_active, "next valid frame -> AI path resumes (no latch into Raw mode)");
}

// ════════════════════ 4. Emergency override ════════════════════
static void testEmergency(HybridController& ctrl) {
    std::printf("\n=== TEST 4: emergency override (pedal >= 85%%) ===\n");
    DeterministicModel det; SafetyLayer sl;
    int n = 0, badAI = 0, badEq = 0;
    for (DriveMode m : {DriveMode::NORMAL, DriveMode::SPORT}) {
        ctrl.restoreMode(m);
        for (double p = 0.85; p <= 1.0001; p += 0.01)
            for (double spd = 0; spd <= 55; spd += 5)
                for (int kind = 0; kind < 2; ++kind) {
                    SensorInput s{}; s.speed = spd;
                    s.pedal_accel = kind == 0 ? std::min(p, 1.0) : 0.0;
                    s.pedal_brake = kind == 1 ? std::min(p, 1.0) : 0.0;
                    // prev_pedal far from current: worst case for any smoothing/lag
                    ControlOutput o = ctrl.process(s, 0.0);
                    double want = sl.clamp(det.compute(s.pedal_accel, s.pedal_brake, s.speed), spd).first;
                    ++n;
                    if (o.ai_active) ++badAI;
                    if (std::fabs(o.acceleration - want) > 1e-12) ++badEq;
                }
    }
    std::printf("  cases tested: %d\n", n);
    check(badAI == 0, "AI bypassed (ai_active=false) in every case -> zero AI delay");
    check(badEq == 0, "same-frame output equals the clamped deterministic value exactly (no lag, no AI term)");

    // Boundary: 0.84 must NOT trigger the override, 0.85 must.
    ctrl.restoreMode(DriveMode::NORMAL);
    SensorInput a{}; a.speed = 20; a.pedal_accel = 0.84;
    SensorInput b = a; b.pedal_accel = 0.85;
    check(ctrl.process(a, 0.0).ai_active, "0.84 pedal -> AI still active (below threshold)");
    check(!ctrl.process(b, 0.0).ai_active, "0.85 pedal -> AI bypassed (at threshold)");
}

// ════════════════════ 5. Property / fuzz test ════════════════════
static void testProperty(HybridController& trained, int N) {
    std::printf("\n=== TEST 5: property test — |output| limits over %d random inputs per config ===\n", N);
    std::mt19937 rng(20260609);
    std::uniform_real_distribution<double> pedal(-0.2, 1.2), spd(-5, 65), rate(0, 1);
    HybridController untrained, hostile;
    // Hostile network: huge output weights/bias so the AI "wants" absurd corrections.
    for (auto& w : hostile.ode().l3.W[0]) w *= 100.0;
    hostile.ode().l3.b[0] = 50.0;
    for (auto& w : hostile.res().l2.W[0]) w *= 100.0;
    hostile.res().l2.b[0] = 50.0;

    struct Cfg { const char* name; HybridController* c; };
    for (Cfg cfg : {Cfg{"trained", &trained}, Cfg{"untrained", &untrained}, Cfg{"hostile-weights", &hostile}}) {
        double mn = 1e9, mx = -1e9; long viol = 0, nonfinite = 0;
        for (int i = 0; i < N; ++i) {
            SensorInput s{};
            s.pedal_accel = pedal(rng); s.pedal_brake = pedal(rng);
            s.speed = spd(rng); s.timestamp = i * Constants::DT;
            cfg.c->restoreMode(static_cast<DriveMode>(i % 3));
            double prev = rate(rng) < 0.2 ? -1.0 : pedal(rng);
            double a = cfg.c->process(s, prev).acceleration;
            if (!std::isfinite(a)) { ++nonfinite; continue; }
            mn = std::min(mn, a); mx = std::max(mx, a);
            if (a > Constants::MAX_ACCEL + 1e-9 || a < -Constants::MAX_BRAKE - 1e-9) ++viol;
        }
        std::printf("  %-16s min=%.3f max=%.3f violations=%ld non-finite=%ld\n", cfg.name, mn, mx, viol, nonfinite);
        check(viol == 0 && nonfinite == 0, std::string(cfg.name) + ": output always in [-8.0, +4.0] and finite");
    }

    // Non-finite sensor values (NaN / inf) — a spoofed sensor can send these.
    std::printf("  -- NaN / Inf sensor injection --\n");
    const double NaN = std::numeric_limits<double>::quiet_NaN(), INF = std::numeric_limits<double>::infinity();
    struct Bad { const char* what; double pa, pb, sp; bool strict; };
    for (Bad b : {Bad{"pedal_accel=NaN", NaN, 0, 20, true}, Bad{"pedal_brake=NaN", 0.5, NaN, 20, false},
                  Bad{"speed=NaN", 0.5, 0, NaN, true}, Bad{"pedal_accel=+Inf", INF, 0, 20, true}, Bad{"speed=+Inf", 0.5, 0, INF, true}}) {
        SensorInput s{}; s.pedal_accel = b.pa; s.pedal_brake = b.pb; s.speed = b.sp;
        trained.restoreMode(DriveMode::NORMAL);
        ControlOutput o = trained.process(s, 0.0);
        bool ok = std::isfinite(o.acceleration) && o.acceleration <= 4.0 && o.acceleration >= -8.0 && !o.ai_active;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s -> fail-safe, out=%.3f m/s2 ", b.what, o.acceleration);
        // A corrupted accel/speed reading should never yield throttle: require <= 0.5 m/s2
        check(ok && (!b.strict || o.acceleration <= 0.5), buf);
    }
}

int main(int argc, char** argv) {
    std::string cmd = argc > 1 ? argv[1] : "all";
    int N = argc > 2 ? std::atoi(argv[2]) : 100000;
    DriverSimulator sim; MetricsEvaluator ev; HybridController ctrl;
    train(ctrl, sim.generate(DriverSimulator::Profile::JERKY, 60.0));   // same training as main.cpp

    if (cmd == "scenarios" || cmd == "all") testScenarios(ctrl, sim, ev, true);
    if (cmd == "modes"     || cmd == "all") testModes(ctrl, sim, ev);
    if (cmd == "attack"    || cmd == "all") testAttack(ctrl, sim);
    if (cmd == "fallback"  || cmd == "all") testFallbackChannels(ctrl);
    if (cmd == "emergency" || cmd == "all") testEmergency(ctrl);
    if (cmd == "property"  || cmd == "all") testProperty(ctrl, N);
    if (cmd != "scenarios" && cmd != "modes" && cmd != "attack" && cmd != "fallback" && cmd != "emergency" && cmd != "property" && cmd != "all") {
        std::printf("usage: pedal_tests <scenarios|modes|attack|fallback|emergency|property|all> [N]\n"); return 2;
    }
    std::printf("\n%s  (%d failed check%s)\n", g_fail ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
