#pragma once

#include <vector>

namespace nbody {
struct Vec3f {
    float x{}, y{}, z{};
};

struct Particle {
    Vec3f position{};
    Vec3f velocity{};
    float mass{1.0f};
};

using ParticleState = std::vector<Particle>;
}
