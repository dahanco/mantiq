// include/strata/spec/window_split.hpp - whole-or-halves verify window, chosen by timing.
//
// PolyStrata's strata-poly rule (docs/BACKENDS.md, "What was tuned"): its verify window can run its tokens as one
// call ("whole": the card and the CPU take turns at every layer, the layer's weights are read once) or in two
// token halves ("halves": the card works on one half's layer while the CPU computes the other half's experts; the
// layer is read twice).  Which is faster depends on the card, the CPU and how much of a token is left to the CPU,
// so the engine times BOTH for every window width, three windows each, takes the faster and gives the other every
// 32nd window.  This mirrors the split window Mantiq already captures (`Verifier::set_split`, `--spec-split` was
// the fixed-halves arm) without committing to either mode for the whole run.
//
// Both modes are exact (`--spec-split`: 256/256 tokens the same as whole on the Qwopus pack, RNG seed fixed).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::spec {

class WindowSplitPolicy {
public:
    static constexpr int kMaxT = 16;     // largest window width tracked (DraftPolicy::kMaxT is 16)
    static constexpr int kProbes = 3;    // timed windows of each mode before one is chosen
    static constexpr int kReprobe = 32;  // windows of the chosen mode before the other is timed again

    /// The mode the next window of width T should use (false = whole, true = halves).
    bool split(int T) const {
        if (T < 2 || T > kMaxT) return false;   // one token: nothing to split
        const Slot& s = s_[T];
        if (s.n[0] < kProbes) return false;     // the first three windows whole ...
        if (s.n[1] < kProbes) return true;      // ... then three halves
        const int chosen = s.chosen >= 0 ? s.chosen : (s.mean[1] < s.mean[0] ? 1 : 0);
        const bool probe = s.chosen >= 0 && s.since >= kReprobe;
        return probe ? chosen == 0 : chosen == 1;
    }

    /// One window of width T ran in mode `split_mode` and took `ms` (wall time of the verify window itself).
    void observe(int T, bool split_mode, double ms) {
        if (T < 2 || T > kMaxT || !(ms > 0.0)) return;
        Slot& s = s_[T];
        const int m = split_mode ? 1 : 0;
        if (s.n[m] == 0)
            s.mean[m] = ms;
        else if (s.n[m] < kProbes)
            s.mean[m] = (s.mean[m] * (double) s.n[m] + ms) / (double) (s.n[m] + 1);
        else if (s.chosen >= 0 && m != s.chosen)
            s.mean[m] = 0.5 * s.mean[m] + 0.5 * ms;   // the periodic re-probe of the mode not in use
        else
            s.mean[m] = 0.75 * s.mean[m] + 0.25 * ms;   // the mode in use: per-window EMA
        ++s.n[m];
        if (s.n[0] < kProbes || s.n[1] < kProbes) return;
        const int was = s.chosen;
        if (s.chosen < 0) {
            s.chosen = s.mean[1] < s.mean[0] ? 1 : 0;
            s.since = 0;
        } else if (m == s.chosen) {
            ++s.since;
        } else {   // the periodic re-probe of the other mode landed: decide again
            s.chosen = s.mean[1] < s.mean[0] ? 1 : 0;
            s.since = 0;
        }
        if (s.chosen != was && std::getenv("STRATA_WINDOW_SPLIT_DEBUG") != nullptr)
            std::fprintf(stderr, "mntq window split: T%d -> %s (whole %.2f ms, halves %.2f ms)\n", T,
                         s.chosen ? "halves" : "whole", s.mean[0], s.mean[1]);
    }

    /// Debug text: for each width with samples, the means and the chosen mode ("T4 whole 21.9 halves 19.4 -> halves").
    int chosen(int T) const { return (T >= 2 && T <= kMaxT) ? s_[T].chosen : -1; }
    int count(int T, int mode) const { return (T >= 2 && T <= kMaxT) ? s_[T].n[mode & 1] : 0; }
    double mean(int T, int mode) const { return (T >= 2 && T <= kMaxT) ? s_[T].mean[mode & 1] : 0.0; }
    std::string text() const {
        std::string out;
        char b[96];
        for (int T = 2; T <= kMaxT; ++T) {
            const Slot& s = s_[T];
            if (s.n[0] == 0 && s.n[1] == 0) continue;
            std::snprintf(b, sizeof b, "%sT%d: whole %.1f(%d) halves %.1f(%d)%s", out.empty() ? "" : " | ", T,
                          s.mean[0], s.n[0], s.mean[1], s.n[1],
                          s.chosen < 0 ? " -> ?" : (s.chosen ? " -> halves" : " -> whole"));
            out += b;
        }
        return out;
    }

private:
    struct Slot {
        int n[2] = {0, 0};
        double mean[2] = {0.0, 0.0};
        int chosen = -1;   // -1 until both modes have kProbes samples
        int since = 0;     // windows of the chosen mode since the other was last timed
    };
    Slot s_[kMaxT + 1];
};

}  // namespace strata::spec
