#include "nbody/ParticleState.h"
#ifdef NBODY_VERIFY_CUDA
#include "nbody/detail/GpuKernels.h"
#endif
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using nbody::ParticleState;
using Force = std::array<double, 3>;

Force direct_force(const ParticleState& particles, std::size_t i, double gravity, double softening) {
    Force acc{};
    for (std::size_t j = 0; j < particles.size(); ++j) {
        if (i == j) continue;
        const auto& a = particles[i].position;
        const auto& b = particles[j].position;
        Force delta{double(b.x)-a.x, double(b.y)-a.y, double(b.z)-a.z};
        double dist2 = softening * softening;
        for (double component : delta) dist2 += component * component;
        double factor = gravity * particles[j].mass / (dist2 * std::sqrt(dist2));
        for (std::size_t axis = 0; axis < acc.size(); ++axis) acc[axis] += delta[axis] * factor;
    }
    return acc;
}

int main() {
    ParticleState pair(2);
    pair[0].position.x = -1.0f;
    pair[1].position.x = 1.0f;
    pair[0].mass = 2.0f;
    pair[1].mass = 3.0f;
    auto a = direct_force(pair, 0, 1.0, 0.0);
    auto b = direct_force(pair, 1, 1.0, 0.0);
    if (a[0] != 0.75 || b[0] != -0.5 || a[1] != 0 || b[2] != 0 ||
        pair[0].mass * a[0] + pair[1].mass * b[0] != 0)
        throw std::runtime_error("Two-body force or momentum balance failed");
    std::cout << "PASS CPU analytic two-body reference\n";

#ifdef NBODY_VERIFY_CUDA
    using namespace nbody::gpu_detail;
    ParticleState cluster(257);
    for (std::size_t i = 0; i < cluster.size(); ++i) {
        cluster[i].position = {float((i * 13) % 37) / 11.0f,
                               float((i * 23) % 43) / 13.0f,
                               float((i * 53) % 97) / 17.0f};
        cluster[i].mass = 0.2f + float(i % 9) / 10.0f;
    }
    for (const auto& name : variants()) {
        Config config;
        config.block = 128;
        config.variant = name;
        config.theta = 0.0f;
        Solver solver(cluster.size(), config);
        solver.reset(cluster);
        solver.force();
        const auto result = solver.acceleration();
        for (std::size_t i = 0; i < result.size(); ++i) {
            Force expected = direct_force(cluster, i, config.gravity, config.softening);
            Force actual{result[i].x, result[i].y, result[i].z};
            for (std::size_t axis = 0; axis < actual.size(); ++axis) {
                if (!(std::abs(actual[axis] - expected[axis]) <=
                      0.003 * (1.0 + std::abs(expected[axis]))))
                    throw std::runtime_error("GPU force mismatch for " + name);
            }
        }
        std::cout << "PASS " << name << " (257 particles)\n";
    }
#endif
}
