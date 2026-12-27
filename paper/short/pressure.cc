// Top-2 kernel. A zero return for a trial is inconclusive.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
using Int = std::int64_t;
constexpr int E = 8;
using Vec = std::array<Int,E>;

// Reject a trial only if the anchor must fall below zero.
// u is always a componentwise upper bound for any supporting bias in the trial.
bool trial(int n, int cap, int rounds, const Int* p, const Int* table,
           int mark, Vec u, std::array<std::vector<Int>,E>& tighter) {
    for (int it = 0; it < rounds; ++it) {
        Vec next = u;
        for (auto& v : tighter) v.clear();
        for (int a = 0; a < n; ++a) {
            const auto* q = p+a*E;
            Int first = -(Int(1)<<60), second = first, third = first;
            int i = -1, j = -1;
            for (int l = 0; l < E; ++l) {
                const Int value = q[l] + u[l];
                if (value > first) {
                    third = second; second = first; first = value; j = i; i = l;
                } else if (value > second) {
                    third = second; second = value; j = l;
                } else {
                    third = std::max(third, value);
                }
            }
            // Only these two columns can have a strictly smaller threshold.
            if (first > third) tighter[i].push_back(third-q[i]);
            if (second > third) tighter[j].push_back(third-q[j]);
        }
        for (int i = 0; i < E; ++i) {
            auto& v = tighter[i];
            if (int(v.size()) > cap) {
                // The H+1 smallest thresholds would be strictly beaten above this value.
                if (i == mark) return true;
                std::nth_element(v.begin(), v.begin()+cap, v.end());
                next[i] = v[cap];
            }
        }
        if (next == u) return false;
        // Propagate all vertex inequalities. Triangle inequalities make one pass sufficient.
        u = next;
        for (int i = 0; i < E; ++i) for (int j = 0; j < E; ++j)
            u[j] = std::min(u[j], next[i] + table[i*E+j]);
        if (u[mark] < 0) return true;
    }
    return false;
}
}

extern "C" int pressure(int n, int cap, int rounds, const Int* p, const Int* table,
                        const std::uint8_t* f, const std::uint8_t* candidates,
                        std::uint8_t* rejected) {
    std::array<std::vector<Int>,E> tighter;
    for (auto& v : tighter) v.reserve(n);
    int trials = 0;
    for (int a = 0; a < n; ++a) {
        rejected[a] = 0;
        if (!candidates[a]) continue;
        const auto* q = p+a*E;
        const int mark = f[a];
        // At most one expert can strictly beat the marked expert.
        bool failed = true;
        for (int r = 0; r < E; ++r) {
            if (r == mark) continue;
            Vec upper, u;
            for (int j = 0; j < E; ++j)
                upper[j] = j == r ? table[mark*E+j] : q[mark]-q[j];
            u = upper;
            for (int i = 0; i < E; ++i) for (int j = 0; j < E; ++j)
                u[j] = std::min(u[j],upper[i]+table[i*E+j]);
            if (u[mark] < 0) continue;
            ++trials;
            if (!trial(n,cap,rounds,p,table,mark,u,tighter)) {
                failed = false;
                break;
            }
        }
        rejected[a] = failed;
    }
    return trials;
}
