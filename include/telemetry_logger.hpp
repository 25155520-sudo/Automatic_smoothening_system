#pragma once
#include "types.hpp"

class TelemetryLogger {
public:
    explicit TelemetryLogger(const std::string& path) : path_(path) {}

    void write(const std::vector<TelemetryRecord>& records,
               const std::string& scenario) {
        std::ofstream f(path_);
        if (!f) throw std::runtime_error("Cannot open: " + path_);
        f << "time,raw_pedal,ai_smoothed,final_output,speed,ai_active,clamped,mode,scenario\n";
        for (const auto& r : records) {
            f << r.time        << ","
              << r.raw_pedal   << ","
              << r.ai_smoothed << ","
              << r.final_output<< ","
              << r.speed       << ","
              << r.ai_active   << ","
              << r.clamped     << ","
              << r.mode        << ","
              << scenario      << "\n";
        }
    }

    void append(const std::vector<TelemetryRecord>& records,
                const std::string& scenario) {
        // Append without header (for multi-scenario CSV)
        std::ofstream f(path_, std::ios::app);
        if (!f) throw std::runtime_error("Cannot open: " + path_);
        for (const auto& r : records) {
            f << r.time        << ","
              << r.raw_pedal   << ","
              << r.ai_smoothed << ","
              << r.final_output<< ","
              << r.speed       << ","
              << r.ai_active   << ","
              << r.clamped     << ","
              << r.mode        << ","
              << scenario      << "\n";
        }
    }

private:
    std::string path_;
};
