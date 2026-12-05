#pragma once
#include "types.hpp"

struct Metrics {
    double variance_raw;
    double variance_smoothed;
    double smoothness_gain_pct;
    double avg_response_delay;
    int    safety_violations;
    double sensor_attack_blocks;
    std::string scenario;
};

class MetricsEvaluator {
public:
    Metrics evaluate(const std::vector<TelemetryRecord>& records,
                     const std::string& scenario) const {
        Metrics m{};
        m.scenario = scenario;

        std::vector<double> raw, smooth;
        int violations = 0;

        for (const auto& r : records) {
            raw.push_back(r.raw_pedal);
            smooth.push_back(r.final_output);
            if (r.clamped) ++violations;
        }

        m.variance_raw      = variance(raw);
        m.variance_smoothed = variance(smooth);
        m.smoothness_gain_pct = 100.0 * (1.0 - m.variance_smoothed /
                                          std::max(m.variance_raw, 1e-9));
        m.safety_violations   = violations;

        // Response delay: average cross-correlation lag (simplified)
        m.avg_response_delay = estimateDelay(raw, smooth);

        return m;
    }

    void print(const Metrics& m) const {
        std::cout << "\n╔══════════════════════════════════════════╗\n";
        std::cout <<   "║  METRICS: " << m.scenario;
        for (int i = m.scenario.size(); i < 31; ++i) std::cout << ' ';
        std::cout <<   "║\n";
        std::cout <<   "╠══════════════════════════════════════════╣\n";
        printf("║  Variance raw output    : %8.4f          ║\n", m.variance_raw);
        printf("║  Variance smooth output : %8.4f          ║\n", m.variance_smoothed);
        printf("║  Smoothness gain        : %7.2f %%         ║\n", m.smoothness_gain_pct);
        printf("║  Avg response delay     : %8.4f s         ║\n", m.avg_response_delay);
        printf("║  Safety clamp events    : %8d          ║\n", m.safety_violations);
        std::cout <<   "╚══════════════════════════════════════════╝\n";
    }

private:
    double variance(const std::vector<double>& v) const {
        if (v.empty()) return 0.0;
        double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
        double var  = 0.0;
        for (double x : v) var += (x - mean) * (x - mean);
        return var / v.size();
    }

    double estimateDelay(const std::vector<double>& ref,
                         const std::vector<double>& sig) const {
        // Find lag of maximum cross-correlation (max lag = 10 samples = 0.5s)
        int maxLag = std::min(10, (int)ref.size() - 1);
        double bestCorr = -1e9;
        int bestLag = 0;
        for (int lag = 0; lag <= maxLag; ++lag) {
            double corr = 0.0;
            for (size_t i = lag; i < ref.size(); ++i)
                corr += ref[i] * sig[i - lag];
            if (corr > bestCorr) { bestCorr = corr; bestLag = lag; }
        }
        return bestLag * Constants::DT;
    }
};
