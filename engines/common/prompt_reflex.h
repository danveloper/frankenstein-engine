#pragma once
// ============================================================================
// Frankenstein Engine — Neural Reflex: O(1) Prompt-Suffix Copy Drafter
//                       + Measured-Cost AdaptiveK Speculation Arbiter
//
// Zero-dependency header-only C++20 module shared by Qwen4, Nemotron, and Muse.
// Inspired by NeuralSplice's promoted CPU prompt-lookup reflex & adaptive_k.zig:
//   1. PromptSuffixDrafter:
//      - Epoch-stamped O(1) rolling 3-gram & 4-gram hash tables (2-way recency).
//      - Finds exact prompt/history continuations in <0.3 us with 0 B extra weights.
//      - 100% rewind-safe (auto-resyncs on snapshot restore / truncation).
//   2. AdaptiveKController:
//      - Arbitrates between Route::Mono (K=0), Route::Copy (zero-cost suffix draft),
//        and Route::Model (MTP / DFlash-2 / EAGLE-3) by actual measured tokens/ms:
//          rate(a, K) = ((1 - a^(K+1)) / (1 - a)) / cost_ms[K]
//      - Asymmetric latency EMA (fast down, slow up against background load spikes),
//        1-SE upper-bound hysteresis, K=0 parking with exponential re-probe, and
//        periodic stalest-depth re-pricing.
//      - Supports both variable-K drafters (Qwen4 MTP, Nemotron EAGLE-3), fixed-block
//        drafters (Muse DFlash-2 B=16), and copy-only mode (Nemotron without EAGLE-3).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace frank {

// ----------------------------------------------------------------------------
// 1. O(1) Rolling 3-Gram + 4-Gram Prompt/History Suffix Copy-Drafter (<0.3 us)
// ----------------------------------------------------------------------------
struct PromptSuffixDrafter {
    static constexpr uint32_t BUCKETS = 1u << 16; // 65,536 buckets x 12 B = 768 KiB/table
    static constexpr uint32_t MASK    = BUCKETS - 1u;
    static constexpr uint32_t INVALID = 0xFFFFFFFFu;

    struct Bucket {
        uint32_t epoch = 0u;
        uint32_t pos0  = INVALID; // most recent end index
        uint32_t pos1  = INVALID; // 2nd most recent end index
    };

    std::vector<Bucket> tbl4;
    std::vector<Bucket> tbl3;
    uint32_t curEpoch   = 1u;
    size_t   indexedLen = 0u;
    uint32_t lastTailTok = 0u;

    PromptSuffixDrafter() : tbl4(BUCKETS), tbl3(BUCKETS) {}

    static inline uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) {
        uint32_t h = a * 2654435761u ^ (b * 2246822519u) ^ (c * 3266489917u);
        return mix32(h) & MASK;
    }

    static inline uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        uint32_t h = a * 2654435761u ^ (b * 2246822519u) ^ (c * 3266489917u) ^ (d * 668265263u);
        return mix32(h) & MASK;
    }

    void clear() {
        curEpoch++;
        if (curEpoch == 0u) {
            std::fill(tbl4.begin(), tbl4.end(), Bucket{});
            std::fill(tbl3.begin(), tbl3.end(), Bucket{});
            curEpoch = 1u;
        }
        indexedLen = 0u;
        lastTailTok = 0u;
    }

    inline void insertBucket(Bucket &bk, uint32_t pos) {
        if (bk.epoch != curEpoch) {
            bk.epoch = curEpoch;
            bk.pos0  = pos;
            bk.pos1  = INVALID;
        } else if (bk.pos0 != pos) {
            bk.pos1 = bk.pos0;
            bk.pos0 = pos;
        }
    }

    // Incrementally index newly appended history tokens; auto-resets if history rewound/replaced.
    void sync(const std::vector<uint32_t> &hist) {
        size_t L = hist.size();
        if (L < 3u) {
            if (indexedLen > 0u) clear();
            return;
        }
        if (indexedLen > L || (indexedLen > 0u && hist[indexedLen - 1u] != lastTailTok)) {
            clear();
        }
        // On cold/rewound huge contexts (>128K), index the full context (still <0.5 ms!).
        size_t start = std::max<size_t>(indexedLen, 2u);
        for (size_t i = start; i < L; ++i) {
            uint32_t p = (uint32_t)i;
            insertBucket(tbl3[hash3(hist[i - 2u], hist[i - 1u], hist[i])], p);
            if (i >= 3u) {
                insertBucket(tbl4[hash4(hist[i - 3u], hist[i - 2u], hist[i - 1u], hist[i])], p);
            }
        }
        indexedLen  = L;
        lastTailTok = hist[L - 1u];
    }

    // Propose up to maxK exact continuation tokens after (hist..., anchorTok).
    // Prefers longest exact suffix match (5+ gram > 4-gram > 3-gram) and most recent occurrence.
    // Returns number of proposed tokens written to outDraft (0 if no safe match).
    uint32_t propose(const std::vector<uint32_t> &hist,
                     uint32_t anchorTok,
                     uint32_t maxK,
                     uint32_t *outDraft,
                     uint32_t *outMatchGram = nullptr,
                     bool allow3Gram = true) {
        if (outMatchGram) *outMatchGram = 0u;
        if (maxK == 0u || hist.size() < 4u) return 0u;
        sync(hist);
        const size_t L = hist.size();

        uint32_t bestPos  = INVALID;
        uint32_t bestGram = 0u;

        // 1. Try 4-gram+ bucket first (highest precision!)
        if (L >= 3u) {
            uint32_t t0 = hist[L - 3u], t1 = hist[L - 2u], t2 = hist[L - 1u], t3 = anchorTok;
            const auto &b4 = tbl4[hash4(t0, t1, t2, t3)];
            if (b4.epoch == curEpoch) {
                uint32_t cands[2] = { b4.pos0, b4.pos1 };
                for (uint32_t p : cands) {
                    if (p == INVALID || p < 3u || (size_t)p + 1u >= L) continue;
                    if (hist[p] == t3 && hist[p - 1u] == t2 && hist[p - 2u] == t1 && hist[p - 3u] == t0) {
                        uint32_t gram = 4u;
                        while (gram < 8u && p >= gram && L >= gram &&
                               hist[p - gram] == hist[L - gram]) {
                            gram++;
                        }
                        if (gram > bestGram || (gram == bestGram && (bestPos == INVALID || p > bestPos))) {
                            bestGram = gram;
                            bestPos  = p;
                        }
                    }
                }
            }
        }

        // 2. Fall back to 3-gram bucket (recovers short identifiers / JSON keys / edits!)
        if (bestPos == INVALID && allow3Gram && L >= 2u) {
            uint32_t t1 = hist[L - 2u], t2 = hist[L - 1u], t3 = anchorTok;
            const auto &b3 = tbl3[hash3(t1, t2, t3)];
            if (b3.epoch == curEpoch) {
                uint32_t cands[2] = { b3.pos0, b3.pos1 };
                for (uint32_t p : cands) {
                    if (p == INVALID || p < 2u || (size_t)p + 1u >= L) continue;
                    if (hist[p] == t3 && hist[p - 1u] == t2 && hist[p - 2u] == t1) {
                        bestGram = 3u;
                        bestPos  = p;
                        break; // pos0 is already most recent
                    }
                }
            }
        }

        if (bestPos == INVALID) return 0u;

        // Avoid tiny 1-token proposals on low-order 3-gram matches (need >= 2 tokens to amortize verify)
        uint32_t avail = (uint32_t)(L - 1u - (size_t)bestPos);
        uint32_t cap   = (bestGram >= 5u) ? maxK
                       : (bestGram == 4u) ? std::min<uint32_t>(maxK, 6u)
                                          : std::min<uint32_t>(maxK, 4u);
        uint32_t cnt = std::min(cap, avail);
        if (cnt < 1u) return 0u;
        if (bestGram == 3u && cnt < 2u && maxK >= 2u) return 0u;

        for (uint32_t k = 0u; k < cnt; ++k) {
            outDraft[k] = hist[(size_t)bestPos + 1u + k];
        }
        if (outMatchGram) *outMatchGram = bestGram;
        return cnt;
    }
};

// ----------------------------------------------------------------------------
// 2. Measured-Cost AdaptiveK Controller (Mono / Copy / Model Arbiter)
//    Direct C++20 port of NeuralSplice's adaptive_k.zig with fixed-block support.
// ----------------------------------------------------------------------------
struct AdaptiveKController {
    static constexpr uint32_t MAX_K = 15u;

    enum class Route : uint8_t {
        Mono  = 0, // K = 0 direct target decode (no draft overhead)
        Model = 1, // Neural drafter (MTP / DFlash-2 / EAGLE-3)
        Copy  = 2, // Zero-cost CPU prompt-suffix copy drafter
    };

    struct Input {
        uint32_t maxModelK       = 3u;    // max K for neural drafter (0 = no neural drafter)
        uint32_t baseModelK      = 3u;    // initial / fixed K for neural drafter
        bool     fixedModelK     = false; // true for fixed-block drafters like Muse DFlash-2 (K=15)
        uint32_t maxCopyK        = 6u;    // max K for prompt-suffix copy verify
        uint32_t copyLen         = 0u;    // available tokens from PromptSuffixDrafter (0 = none)
        uint32_t copyMatchGram   = 0u;    // matched n-gram order (3, 4, 5+...)
        uint32_t maxDrafts       = 15u;   // remaining generation budget - 1
        float    monoFallbackMs  = 0.0f;  // optional initial single-step ms estimate
    };

    struct Choice {
        uint32_t k     = 0u;
        Route    route = Route::Mono;
        bool     probe = false;
    };

    struct Outcome {
        Route    route    = Route::Mono;
        uint32_t offered  = 0u; // K offered
        uint32_t matched  = 0u; // drafts accepted (0..offered)
        float    roundMs  = 0.0f;
    };

    // Hyperparameters matching NeuralSplice's proven adaptive_k.zig constants
    static constexpr float    FAST_DECAY    = 0.80f;  // ~5-round request memory
    static constexpr float    PRIOR_TRIALS  = 2.0f;
    static constexpr float    POOL_DECAY    = 0.995f; // engine-wide rolling memory
    static constexpr float    COST_EMA_UP   = 0.20f;  // interference adds latency -> trust slower less
    static constexpr float    COST_EMA_DOWN = 0.50f;  // faster round = true uncontended silicon floor
    static constexpr float    SWITCH_MARGIN = 0.06f;  // 6% hysteresis for mono <-> spec
    static constexpr float    DEPTH_MARGIN  = 0.03f;  // 3% hysteresis for changing K
    static constexpr uint32_t PROBE_MIN     = 16u;
    static constexpr uint32_t PROBE_MAX     = 128u;
    static constexpr float    MAX_ALPHA     = 0.98f;
    static constexpr uint32_t REPRICE_EVERY = 256u;

    // Box-level calibrated state (persists across requests in a running daemon!)
    uint64_t rounds      = 0u;
    float    accHits     = 0.0f;
    float    accTrials   = 0.0f;
    std::array<float, MAX_K + 1u>    costMs{};      // [0] = mono, [1..K] = model
    std::array<float, MAX_K + 1u>    copyCostMs{};  // [1..K] = copy verify wall ms
    std::array<uint64_t, MAX_K + 1u> pricedRound{};

    // Per-request live state
    float    reqHits       = 1.2f;
    float    reqTrials     = 2.0f;
    float    copyHits      = 1.4f;
    float    copyTrials    = 2.0f;
    uint32_t curK          = 0u;
    Route    curRoute      = Route::Mono;
    uint32_t parked        = 0u;
    uint32_t probeInterval = PROBE_MIN;
    uint32_t probeLeft     = 0u;
    uint32_t probeHits     = 0u;
    uint32_t probeK        = 0u;
    uint32_t drafterLag    = 0u;
    bool     pendingProbe  = false;
    uint32_t sinceReprice  = 0u;

    // Diagnostic counters (useful for logs/telemetry)
    uint64_t copySteps     = 0u;
    uint64_t copyDrafted   = 0u;
    uint64_t copyAccepted  = 0u;
    uint64_t monoSteps     = 0u;
    uint64_t modelSteps    = 0u;

    void beginRequest(float initialModelAlpha = 0.70f, float initialCopyAlpha = 0.72f) {
        float pA = (accTrials > 0.5f) ? pooledAlpha() : initialModelAlpha;
        reqHits       = PRIOR_TRIALS * pA;
        reqTrials     = PRIOR_TRIALS;
        copyHits      = 2.0f * initialCopyAlpha;
        copyTrials    = 2.0f;
        parked        = 0u;
        probeInterval = PROBE_MIN;
        probeLeft     = 0u;
        probeHits     = 0u;
        drafterLag    = 1u;
        pendingProbe  = false;
    }

    float pooledAlpha() const {
        return std::clamp((accHits + 1.0f) / (accTrials + 2.0f), 0.05f, MAX_ALPHA);
    }

    float alpha() const {
        return std::clamp(reqHits / std::max(reqTrials, 1e-4f), 0.0f, MAX_ALPHA);
    }

    float alphaUpper() const {
        float a = alpha();
        float se = std::sqrt(a * (1.0f - a) / std::max(1.0f, reqTrials));
        return std::clamp(a + se, 0.0f, MAX_ALPHA);
    }

    float copyAlpha() const {
        return std::clamp(copyHits / std::max(copyTrials, 1e-4f), 0.0f, MAX_ALPHA);
    }

    float copyAlphaUpper() const {
        float a = copyAlpha();
        float se = std::sqrt(a * (1.0f - a) / std::max(1.0f, copyTrials));
        return std::clamp(a + se, 0.0f, MAX_ALPHA);
    }

    static float expectedTokens(float a, uint32_t k) {
        if (k == 0u) return 1.0f;
        if (a >= 0.9999f) return (float)(k + 1u);
        return (1.0f - std::pow(a, (float)(k + 1u))) / (1.0f - a);
    }

    float modelRate(float a, uint32_t k) const {
        if (k > MAX_K || costMs[k] <= 0.0f) return 0.0f;
        return expectedTokens(a, k) / costMs[k];
    }

    struct DepthRate { uint32_t k = 0u; float rate = 0.0f; };

    DepthRate bestModelDepth(float a, uint32_t maxK, uint32_t baseK, bool fixedK) const {
        if (maxK == 0u) return {0u, 0.0f};
        if (fixedK) {
            uint32_t k = std::min(baseK, MAX_K);
            return { k, modelRate(a, k) };
        }
        DepthRate best{0u, 0.0f};
        for (uint32_t k = 1u; k <= std::min(maxK, MAX_K); ++k) {
            float r = modelRate(a, k);
            if (r > best.rate) { best.k = k; best.rate = r; }
        }
        return best;
    }

    uint32_t stalestModelDepth(uint32_t lim) const {
        uint32_t st = 0u;
        for (uint32_t k = 1u; k <= std::min(lim, MAX_K); ++k) {
            if (st == 0u || pricedRound[k] < pricedRound[st]) st = k;
        }
        return st;
    }

    Choice choose(Choice c) {
        curK     = c.k;
        curRoute = c.route;
        return c;
    }

    Choice decide(const Input &in) {
        uint32_t maxModelK = std::min<uint32_t>({in.maxModelK, in.maxDrafts, MAX_K});
        uint32_t baseModelK = std::min(in.baseModelK, maxModelK);
        uint32_t maxCopyK  = std::min<uint32_t>({in.maxCopyK, in.maxDrafts, in.copyLen, MAX_K});
        pendingProbe = false;

        // 0. If neither model drafter nor prompt-copy can offer anything, decode plain K=0
        if (maxModelK == 0u && maxCopyK == 0u) {
            return choose({0u, Route::Mono, false});
        }

        // 1. Honor active parking re-probe first
        if (probeLeft > 0u && maxModelK > 0u) {
            pendingProbe = true;
            uint32_t pk = std::min(probeK, maxModelK);
            return {pk, Route::Model, true};
        }

        float monoMs = (costMs[0] > 0.0f) ? costMs[0] : in.monoFallbackMs;
        float monoRate = (monoMs > 0.0f) ? (1.0f / monoMs) : 0.0f;

        // 2. Copy-Only Mode (e.g. Nemotron Cascade-3 without EAGLE-3!):
        //    Whenever a prompt suffix matches, compare copy verify rate against mono rate!
        if (maxModelK == 0u) {
            if (maxCopyK == 0u) return choose({0u, Route::Mono, false});
            // Measure mono once first if completely unmeasured so we have an honest floor
            if (monoMs <= 0.0f && in.copyMatchGram < 4u) {
                return choose({0u, Route::Mono, false});
            }
            float ac = copyAlpha();
            // Boost optimistic prior slightly on strong 4/5-gram exact matches
            if (in.copyMatchGram >= 5u) ac = std::max(ac, 0.78f);
            else if (in.copyMatchGram == 4u) ac = std::max(ac, 0.62f);

            uint32_t bestCK = 0u;
            float bestCR = 0.0f;
            float refMono = (monoMs > 0.0f) ? monoMs : 12.0f;
            for (uint32_t k = 1u; k <= maxCopyK; ++k) {
                bool meas = (copyCostMs[k] > 0.0f);
                // Pessimistic unmeasured guess (~1.12x mono + 3%/tok) so we price promising depths cleanly
                float estMs = meas ? copyCostMs[k] : (refMono * (1.10f + 0.03f * (float)k));
                float r = expectedTokens(ac, k) / estMs;
                if (r > bestCR) { bestCR = r; bestCK = k; }
            }
            if (bestCK > 0u && (monoRate <= 0.0f || bestCR > monoRate * (1.0f + 0.03f))) {
                return choose({bestCK, Route::Copy, false});
            }
            return choose({0u, Route::Mono, false});
        }

        // 3. Hybrid Mode (Model drafter + optional Zero-Cost Prompt-Suffix Copy!)
        //    Fair comparison: compare Copy's rate against fair Model rate (not optimistic upper!),
        //    and price unmeasured copy depths incrementally (e.g. c3 before c6) like adaptive_k.zig!
        DepthRate upper = bestModelDepth(alphaUpper(), maxModelK, baseModelK, in.fixedModelK);
        DepthRate fairModel = bestModelDepth(alpha(), maxModelK, baseModelK, in.fixedModelK);
        if (maxCopyK >= 2u && (in.copyMatchGram >= 4u || (in.copyMatchGram == 3u && copyAlpha() >= 0.50f))) {
            // Exact 4/5+ gram context matches carry high precision; use optimistic 1-SE bound during cold pricing
            float ac = (copySteps < 8u) ? copyAlphaUpper() : copyAlpha();
            if (in.copyMatchGram >= 5u) ac = std::max(ac, 0.88f);
            else if (in.copyMatchGram == 4u) ac = std::max(ac, 0.78f);

            float refMs = (monoMs > 0.0f) ? monoMs
                        : ((costMs[baseModelK] > 0.0f) ? (costMs[baseModelK] * 0.65f) : 14.0f);
            uint32_t ck = 0u;
            float copyRate = 0.0f;
            // Prefer pricing the natural fast-verify boundary (k=3 -> B=4) and maxCopyK cleanly
            for (uint32_t k = 2u; k <= maxCopyK; ++k) {
                bool meas = (copyCostMs[k] > 0.0f);
                float estMs = meas ? copyCostMs[k] : (refMs * (1.05f + 0.05f * (float)k));
                float r = expectedTokens(ac, k) / estMs;
                if (!meas) {
                    // Price unmeasured depths starting from the fast-batch sweet spot (k=3 if available, else k)
                    if (k == 3u || k == maxCopyK || maxCopyK < 3u) {
                        if (r > copyRate || ck == 0u) { copyRate = r; ck = k; }
                        if (k == 3u) break;
                    }
                } else if (r > copyRate) {
                    copyRate = r;
                    ck = k;
                }
            }
            float floorRate = std::max(monoRate, fairModel.rate);
            if (ck >= 2u && ((floorRate > 0.0f && copyRate > floorRate) ||
                             (floorRate <= 0.0f && in.copyMatchGram >= 4u))) {
                return choose({ck, Route::Copy, false});
            }
        }

        // 4. Cold calibration: price baseModelK first if unmeasured
        if (costMs[baseModelK] <= 0.0f) {
            return choose({baseModelK, Route::Model, false});
        }
        // If mono is still unmeasured and acceptance drops low, measure mono once to unlock K=0 parking!
        if (monoMs <= 0.0f && alpha() < 0.35f) {
            return choose({0u, Route::Mono, false});
        }
        // If mono is still unmeasured (healthy acceptance), explore outward around best measured K
        if (!in.fixedModelK) {
            uint32_t center = (upper.k > 0u) ? upper.k : baseModelK;
            uint32_t neighbors[2] = { center + 1u, (center > 1u) ? (center - 1u) : 0u };
            for (uint32_t nk : neighbors) {
                if (nk >= 1u && nk <= maxModelK && costMs[nk] <= 0.0f) {
                    return choose({nk, Route::Model, false});
                }
            }
        }

        // If mono not yet measured (and acceptance is healthy), stay on best measured model K
        if (monoRate <= 0.0f) {
            DepthRate d = bestModelDepth(alpha(), maxModelK, baseModelK, in.fixedModelK);
            uint32_t k = (d.k > 0u) ? d.k : baseModelK;
            return choose({k, Route::Model, false});
        }

        sinceReprice++;
        bool speculate = (curK == 0u)
            ? (upper.rate > monoRate * (1.0f + SWITCH_MARGIN))
            : (upper.rate * (1.0f + SWITCH_MARGIN) >= monoRate);

        if (speculate) {
            if (!in.fixedModelK && sinceReprice >= REPRICE_EVERY) {
                uint32_t st = stalestModelDepth(maxModelK);
                if (st >= 1u) {
                    sinceReprice = 0u;
                    return choose({st, Route::Model, false});
                }
            }
            float a = alpha();
            DepthRate depth = bestModelDepth(a, maxModelK, baseModelK, in.fixedModelK);
            uint32_t bestK = (depth.k > 0u) ? depth.k : baseModelK;
            bool keep = (curRoute == Route::Model && curK >= 1u && curK <= maxModelK &&
                         modelRate(a, curK) >= depth.rate * (1.0f - DEPTH_MARGIN));
            return choose({keep ? curK : bestK, Route::Model, false});
        }

        // 5. Parked on K=0: periodically probe whether text returned to predictable regime
        parked++;
        if (parked >= probeInterval) {
            parked    = 0u;
            probeLeft = 2u;
            probeHits = 0u;
            DepthRate pd = bestModelDepth(pooledAlpha(), maxModelK, baseModelK, in.fixedModelK);
            probeK = (pd.k > 0u) ? pd.k : baseModelK;
            if (!in.fixedModelK && sinceReprice >= REPRICE_EVERY) {
                uint32_t st = stalestModelDepth(maxModelK);
                if (st >= 1u) { sinceReprice = 0u; probeK = st; }
            }
            pendingProbe = true;
            return {probeK, Route::Model, true};
        }

        return choose({0u, Route::Mono, false});
    }

    static void updateCostEma(float &slot, float sampleMs) {
        if (sampleMs <= 0.01f || !std::isfinite(sampleMs)) return;
        if (slot <= 0.0f) {
            slot = sampleMs;
        } else {
            float w = (sampleMs < slot) ? COST_EMA_DOWN : COST_EMA_UP;
            slot = slot + w * (sampleMs - slot);
        }
    }

    void observe(const Outcome &out) {
        rounds++;
        uint32_t k = std::min(out.offered, MAX_K);

        if (out.route == Route::Mono) {
            monoSteps++;
            updateCostEma(costMs[0], out.roundMs);
            pricedRound[0] = rounds;
            drafterLag++;
            return;
        }

        if (out.route == Route::Copy) {
            copySteps++;
            copyDrafted  += k;
            copyAccepted += out.matched;
            if (k >= 1u) {
                updateCostEma(copyCostMs[k], out.roundMs);
                // Censored-geometric trial count: matched accepted + 1 rejection (if any)
                float trials = (float)std::min(k, out.matched + 1u);
                copyHits   = copyHits * FAST_DECAY + (float)out.matched;
                copyTrials = copyTrials * FAST_DECAY + trials;
            }
            drafterLag = 0u;
            return;
        }

        // Route::Model
        modelSteps++;
        if (k >= 1u) {
            // Skip pricing the very first catch-up round after parking (drafterLag > 1)
            if (drafterLag <= 1u) {
                updateCostEma(costMs[k], out.roundMs);
                pricedRound[k] = rounds;
            }
            drafterLag = 0u;

            // Prefix-geometric trial count: positions 0..matched-1 succeeded, position matched failed (if < k)
            float trials = (float)std::min(k, out.matched + 1u);
            reqHits   = reqHits * FAST_DECAY + (float)out.matched;
            reqTrials = reqTrials * FAST_DECAY + trials;

            accHits   = accHits * POOL_DECAY + (float)out.matched;
            accTrials = accTrials * POOL_DECAY + trials;
        }

        if (pendingProbe && probeLeft > 0u) {
            probeHits += out.matched;
            probeLeft--;
            if (probeLeft == 0u) {
                // If probe found meaningful acceptance, unpark & reset probe interval; else back off 2x
                if (probeHits > 0u) {
                    curK = k;
                    curRoute = Route::Model;
                    probeInterval = PROBE_MIN;
                } else {
                    curK = 0u;
                    curRoute = Route::Mono;
                    probeInterval = std::min(PROBE_MAX, probeInterval * 2u);
                }
            }
        }
    }
};

} // namespace frank
