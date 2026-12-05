#pragma once
#include "types.hpp"

// ─────────────────────────────────────────────────────────────────────────────
//  Tiny Neural Network in pure C++
//  Architecture: [4 inputs] → [16] → [16] → [1 output]
//  Activation: tanh (bounded, smooth — ideal for control systems)
//  Trained via mini-batch gradient descent.
// ─────────────────────────────────────────────────────────────────────────────

struct Layer {
    std::vector<std::vector<double>> W;  // weights [out][in]
    std::vector<double>              b;  // biases  [out]
    int in_size, out_size;

    Layer(int in, int out, std::mt19937 rng) : in_size(in), out_size(out) {
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / in));
        W.resize(out, std::vector<double>(in));
        b.resize(out, 0.0);
        for (auto& row : W)
            for (auto& w : row)
                w = dist(rng);
    }

    std::vector<double> forward(const std::vector<double>& x) const {
        std::vector<double> out(out_size);
        for (int i = 0; i < out_size; ++i) {
            double sum = b[i];
            for (int j = 0; j < in_size; ++j)
                sum += W[i][j] * x[j];
            out[i] = std::tanh(sum);
        }
        return out;
    }

    // Returns (output, pre-activations) for backprop
    std::pair<std::vector<double>, std::vector<double>>
    forward_full(const std::vector<double>& x) const {
        std::vector<double> pre(out_size), post(out_size);
        for (int i = 0; i < out_size; ++i) {
            double sum = b[i];
            for (int j = 0; j < in_size; ++j)
                sum += W[i][j] * x[j];
            pre[i]  = sum;
            post[i] = std::tanh(sum);
        }
        return {post, pre};
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  NeuralODE  —  approximates continuous smooth dynamics
//  Conceptually: dz/dt = f_nn(z, u)  integrated over one timestep
//  In practice (Euler, DT=0.05): z(t+1) = z(t) + DT * f_nn(z(t), u(t))
//  The "ODE" framing gives it physical grounding — it learns RATES of change.
// ─────────────────────────────────────────────────────────────────────────────
class NeuralODE {
public:
    // Inputs to ODE: [pedal_accel, pedal_brake, speed, base_accel]
    static constexpr int INPUT_DIM  = 4;
    static constexpr int HIDDEN     = 16;
    static constexpr int OUTPUT_DIM = 1;

    Layer l1, l2, l3;
    double lr = 0.003;

    // Accumulated gradients for SGD
    std::vector<std::vector<std::vector<double>>> dW1, dW2, dW3;
    std::vector<std::vector<double>> db1, db2, db3;
    int batch_count = 0;

    NeuralODE(unsigned seed = 42)
        : l1(INPUT_DIM, HIDDEN, makeRng(seed)),
          l2(HIDDEN, HIDDEN, makeRng(seed+1)),
          l3(HIDDEN, OUTPUT_DIM, makeRng(seed+2)) {
        resetGrads();
    }

    static std::mt19937 makeRng(unsigned seed) {
        std::mt19937 r(seed); return r;
    }

    // Forward pass: returns smooth correction ∈ (-1, +1) * MAX_ACCEL * 0.3
    double forward(double pedal_a, double pedal_b, double speed, double base_accel) const {
        std::vector<double> x = normalize(pedal_a, pedal_b, speed, base_accel);
        auto h1 = l1.forward(x);
        auto h2 = l2.forward(h1);
        auto o  = l3.forward(h2);
        return o[0] * Constants::MAX_ACCEL * 0.3; // bounded correction
    }

    // Train one sample, accumulate gradients
    double trainStep(double pedal_a, double pedal_b, double speed,
                     double base_accel, double target_correction) {
        std::vector<double> x = normalize(pedal_a, pedal_b, speed, base_accel);

        // Forward
        auto [h1, pre1] = l1.forward_full(x);
        auto [h2, pre2] = l2.forward_full(h1);
        auto [o,  pre3] = l3.forward_full(h2);

        double pred   = o[0] * Constants::MAX_ACCEL * 0.3;
        double loss   = pred - target_correction;

        // ── Backprop through output scaling ──────────────────────────────
        double dPred  = 2.0 * loss;  // dL/dpred
        double dO0    = dPred * Constants::MAX_ACCEL * 0.3;
        double dtanh3 = 1.0 - o[0] * o[0];

        // Layer 3
        double delta3 = dO0 * dtanh3;
        for (int i = 0; i < l3.in_size; ++i)
            dW3[0][0][i] += delta3 * h2[i];
        db3[0][0] += delta3;

        // Backprop into h2
        std::vector<double> dh2(l2.out_size, 0.0);
        for (int j = 0; j < l3.in_size; ++j)
            dh2[j] += l3.W[0][j] * delta3;

        // Layer 2
        std::vector<double> delta2(HIDDEN);
        for (int i = 0; i < HIDDEN; ++i) {
            double dtanh2 = 1.0 - h2[i] * h2[i];
            delta2[i] = dh2[i] * dtanh2;
        }
        for (int i = 0; i < HIDDEN; ++i)
            for (int j = 0; j < HIDDEN; ++j)
                dW2[0][i][j] += delta2[i] * h1[j];
        for (int i = 0; i < HIDDEN; ++i)
            db2[0][i] += delta2[i];

        // Backprop into h1
        std::vector<double> dh1(HIDDEN, 0.0);
        for (int j = 0; j < HIDDEN; ++j)
            for (int i = 0; i < HIDDEN; ++i)
                dh1[j] += l2.W[i][j] * delta2[i];

        // Layer 1
        std::vector<double> delta1(HIDDEN);
        for (int i = 0; i < HIDDEN; ++i) {
            double dtanh1 = 1.0 - h1[i] * h1[i];
            delta1[i] = dh1[i] * dtanh1;
        }
        for (int i = 0; i < HIDDEN; ++i)
            for (int j = 0; j < INPUT_DIM; ++j)
                dW1[0][i][j] += delta1[i] * x[j];
        for (int i = 0; i < HIDDEN; ++i)
            db1[0][i] += delta1[i];

        batch_count++;
        return loss * loss;
    }

    void applyGradients() {
        if (batch_count == 0) return;
        double scale = lr / batch_count;
        applyLayer(l1, dW1[0], db1[0], scale);
        applyLayer(l2, dW2[0], db2[0], scale);
        applyLayer(l3, dW3[0], db3[0], scale);
        resetGrads();
        batch_count = 0;
    }

private:
    std::vector<double> normalize(double pa, double pb, double spd, double ba) const {
        return {
            pa,
            pb,
            spd / Constants::MAX_SPEED,
            ba  / Constants::MAX_ACCEL
        };
    }

    void resetGrads() {
        auto makeW = [](int r, int c) {
            return std::vector<std::vector<double>>(r, std::vector<double>(c, 0.0));
        };
        dW1 = {makeW(HIDDEN, INPUT_DIM)};
        dW2 = {makeW(HIDDEN, HIDDEN)};
        dW3 = {makeW(OUTPUT_DIM, HIDDEN)};
        db1 = {std::vector<double>(HIDDEN, 0.0)};
        db2 = {std::vector<double>(HIDDEN, 0.0)};
        db3 = {std::vector<double>(OUTPUT_DIM, 0.0)};
    }

    void applyLayer(Layer& layer,
                    const std::vector<std::vector<double>>& dW,
                    const std::vector<double>& db, double scale) {
        for (int i = 0; i < layer.out_size; ++i) {
            for (int j = 0; j < layer.in_size; ++j)
                layer.W[i][j] -= scale * dW[i][j];
            layer.b[i] -= scale * db[i];
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  ResidualSmoother
//  Lightweight 1-layer residual network for driver-specific fine-tuning.
//  Output is added on top of NeuralODE correction.
// ─────────────────────────────────────────────────────────────────────────────
class ResidualSmoother {
public:
    static constexpr int INPUT_DIM  = 3; // [pedal_rate, speed, ode_correction]
    static constexpr int HIDDEN     = 8;

    Layer l1, l2;
    double lr = 0.002;

    ResidualSmoother(unsigned seed = 99)
        : l1(INPUT_DIM, HIDDEN, makeRng(seed)),
          l2(HIDDEN, 1, makeRng(seed+1)) {}

    double forward(double pedal_rate, double speed, double ode_correction) const {
        std::vector<double> x = {
            std::tanh(pedal_rate * 2.0),     // saturate large rates
            speed / Constants::MAX_SPEED,
            ode_correction / Constants::MAX_ACCEL
        };
        auto h = l1.forward(x);
        auto o = l2.forward(h);
        return o[0] * 0.5;  // tiny residual correction in m/s²
    }

    void trainStep(double pedal_rate, double speed,
                   double ode_correction, double target_residual, double lr_scale = 1.0) {
        // Simple single-step SGD (lightweight — residual only needs small fixes)
        std::vector<double> x = {
            std::tanh(pedal_rate * 2.0),
            speed / Constants::MAX_SPEED,
            ode_correction / Constants::MAX_ACCEL
        };
        auto h = l1.forward(x);
        auto o = l2.forward(h);
        double pred  = o[0] * 0.5;
        double err   = pred - target_residual;
        double dOut  = 2.0 * err * 0.5;
        double dtanh = 1.0 - o[0] * o[0];
        double delta = dOut * dtanh;
        for (int j = 0; j < HIDDEN; ++j)
            l2.W[0][j] -= lr * lr_scale * delta * h[j];
        l2.b[0] -= lr * lr_scale * delta;
    }

private:
    static std::mt19937 makeRng(unsigned s) { return std::mt19937(s); }
};
