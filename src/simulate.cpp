#include "nbody/detail/GpuKernels.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    try {
        nbody::gpu_detail::Config config;
        config.variant = argc > 1 ? argv[1] : "packed-tiled";
        const int steps = argc > 2 ? std::stoi(argv[2]) : 100;
        if (argc > 3 || steps < 0) throw std::invalid_argument("expected a nonnegative step count");

        nbody::ParticleState initial(2);
        initial[0].position.x = -1.0f;
        initial[1].position.x = 1.0f;
        initial[0].velocity.y = -0.5f;
        initial[1].velocity.y = 0.5f;
        nbody::gpu_detail::Solver solver(initial.size(), config);
        solver.reset(initial);
        std::cout << "step,particle,x,y,z\n";
        for (int step = 0;; ++step) {
            const auto state = solver.download();
            for (std::size_t i = 0; i < state.size(); ++i) {
                const auto& p = state[i].position;
                std::cout << step << ',' << i << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
            }
            if (step == steps) break;
            solver.step();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\nusage: nbody_simulate [variant] [steps]\n";
        return 1;
    }
}
