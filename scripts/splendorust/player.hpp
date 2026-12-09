#pragma once
#include <cstdint>

namespace duel {
struct Board;
struct Choice;

class Player {
public:
    virtual Choice choose(const Board&, double deadline_ms, bool warm) = 0;
    virtual ~Player() = default;
};
}
