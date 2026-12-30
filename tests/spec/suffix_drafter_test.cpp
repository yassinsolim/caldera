// tests/spec/suffix_drafter_test.cpp - suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "basalt/spec/suffix_drafter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using basalt::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: both propose and propose_after wrap modulo period when best_len >= period
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6] = {};
        const int n = d.propose(6, out);
        check(n == 6 && out[0] == 1 && out[1] == 2 && out[2] == 3 &&
              out[3] == 1 && out[4] == 2 && out[5] == 3, "periodic propose wraps modulo period");

        SuffixDrafter da;
        da.append(doc.data(), 6);
        int32_t out_a[6] = {};
        int match_a = 0;
        const int na = da.propose_after(doc.data() + 6, 3, 6, out_a, &match_a);
        check(na == 6 && match_a >= 3 && std::memcmp(out_a, out, 6 * sizeof(int32_t)) == 0,
              "periodic propose_after wraps modulo period");
    }
    {   // non-periodic repeat (best_len < period): stop at cur instead of wrapping
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[8] = {};
        const int n = d.propose(8, out);
        check(n == 5 && out[0] == 4 && out[1] == 5 && out[2] == 1 && out[3] == 2 && out[4] == 3,
              "non-periodic propose stops at cur");

        SuffixDrafter da;
        da.append(doc.data(), 5);
        int32_t out_a[8] = {};
        int match_a = 0;
        const int na = da.propose_after(doc.data() + 5, 3, 8, out_a, &match_a);
        check(na == 5 && match_a == 3 && std::memcmp(out_a, out, 5 * sizeof(int32_t)) == 0,
              "non-periodic propose_after stops at cur");
    }
    {   // an old source survives later repeats of a common trigram: the longer key still finds it
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 20; ++i) doc.push_back(1000 + i);                       // the source
        for (int r = 0; r < 8; ++r) {                                               // later repeats of the trigram the quote ends on
            for (int i = 0; i < 4; ++i) doc.push_back(2000 + r * 10 + i);
            for (int i = 9; i < 12; ++i) doc.push_back(1000 + i);
            doc.push_back(3000 + r);
        }
        for (int i = 0; i < 12; ++i) doc.push_back(1000 + i);                       // quoting the source again
        d.append(doc.data(), doc.size());
        int32_t out[4];
        const int n = d.propose(4, out);
        check(n == 4 && out[0] == 1012 && out[3] == 1015, "an old source behind a common trigram is found");
        check(d.last_match() >= 12, "its match is the whole quoted stretch");
    }
    {   // a reset forgets the whole history
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 40; ++i) doc.push_back(500 + i);
        d.append(doc.data(), doc.size());
        d.reset();
        d.append(doc.data(), 12);
        int32_t out[4];
        check(d.propose(4, out) == 0 && d.size() == 12, "after a reset an earlier history is not proposed from");
        d.append(&doc[0], 3);   // the first 3 of it again: only the new history is searched
        check(d.propose(4, out) == 4 && out[0] == 503, "the history since the reset is");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {   // propose_after queries speculative suffix continuations without mutating the history
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 32; ++i) doc.push_back(700 + i);
        d.append(doc.data(), doc.size());
        const size_t before = d.size();
        const int32_t extra[] = {705, 706, 707, 708, 709, 710, 711, 712};
        int32_t out_a[8] = {}, out_b[8] = {};
        int match_len = 0;
        const int na = d.propose_after(extra, 8, 8, out_a, &match_len);
        check(d.size() == before, "propose_after leaves indexed history untouched");
        check(na == 8 && match_len == 8 && out_a[0] == 713 && out_a[7] == 720, "propose_after returns exact continuation");
        d.append(extra, 8);
        const int nb = d.propose(8, out_b);
        check(na == nb && std::memcmp(out_a, out_b, 8 * sizeof(int32_t)) == 0, "propose_after matches append + propose");
    }
    {   // sync() extends incrementally on matching prefix and resets cleanly on divergence or shrink
        SuffixDrafter inc(3, 64, 4096);
        std::vector<int32_t> turn1;
        for (int i = 0; i < 64; ++i) turn1.push_back(100 + i);
        inc.sync(turn1.data(), turn1.size());
        check(inc.size() == turn1.size(), "sync from empty indexes initial turn");

        std::vector<int32_t> turn2 = turn1;
        for (int i = 10; i < 18; ++i) turn2.push_back(100 + i);
        inc.sync(turn2.data(), turn2.size());

        SuffixDrafter fresh(3, 64, 4096);
        fresh.append(turn2.data(), turn2.size());
        int32_t oa[8] = {}, ob[8] = {};
        const int na = inc.propose(8, oa);
        const int nb = fresh.propose(8, ob);
        check(na == nb && na == 8 && inc.last_match() == fresh.last_match() &&
              std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync incremental extension matches fresh drafter");

        // exact same sequence is a no-op that still proposes identically
        inc.sync(turn2.data(), turn2.size());
        check(inc.last_match() == 0, "sync clears last_match");
        const int nc = inc.propose(8, oa);
        check(nc == nb && std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync on identical history preserves proposals");

        // divergent sequence resets and does not propose from earlier history
        std::vector<int32_t> other = {100, 101, 102, 999, 100, 101, 102};
        inc.sync(other.data(), other.size());
        const int nd = inc.propose(4, oa);
        check(inc.size() == other.size() && nd == 4 && oa[0] == 999, "sync on divergent history resets stale entries");

        // shorter prefix resets cleanly
        std::vector<int32_t> shorter = {100, 101, 102};
        inc.sync(shorter.data(), shorter.size());
        check(inc.size() == 3 && inc.propose(4, oa) == 0, "sync on shorter history resets");
        inc.sync(nullptr, 0);
        check(inc.size() == 0, "sync to empty clears history");
    }
    {   // an admission can copy the solo index only for the exact prompt and first pick
        const std::vector<int32_t> prompt = {15, 16, 17, 18, 19, 20, 21, 22, 23, 77, 78, 79,
                                             80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91,
                                             15, 16, 17, 18, 19, 20, 21};
        const int32_t pick = 22;
        SuffixDrafter solo(3, 64, 32768);
        solo.sync(prompt.data(), prompt.size());
        solo.append(pick);
        int32_t draft[8] = {};
        check(solo.propose(8, draft) == 8 && draft[0] == 23 && solo.last_match() >= 8,
              "admission fixture has a long suffix match");

        // The old slot can have grown larger tables than the prepared index.
        std::vector<int32_t> old(10000);
        for (size_t i = 0; i < old.size(); ++i) old[i] = 1000 + (int32_t) i;
        SuffixDrafter slot(3, 64, 32768);
        SuffixDrafter reference(3, 64, 32768);
        const auto start_slot = [&] {
            slot.sync(old.data(), old.size());
            reference.sync(old.data(), old.size());
        };
        const auto init_slot = [&](const std::vector<int32_t>& live, int32_t first, bool reused, const char* what) {
            check(slot.sync_and_append(live.data(), live.size(), first, &solo) == reused, what);
            reference.sync(live.data(), live.size());
            reference.append(first);
            check(slot.size() == reference.size() && slot.last_match() == 0, "admission leaves fresh match state");
        };
        const auto compare = [&] {
            int32_t a[8] = {}, b[8] = {};
            const int na = slot.propose(8, a), nb = reference.propose(8, b);
            check(na == nb && slot.last_match() == reference.last_match() &&
                  std::memcmp(a, b, (size_t) na * sizeof(int32_t)) == 0, "admission matches sync plus append");
        };

        start_slot();
        init_slot(prompt, pick, true, "exact history reuses the prepared index");
        compare();
        slot.append(23);
        reference.append(23);
        compare();
        check(solo.size() == prompt.size() + 1 && solo.last_match() >= 8, "reuse leaves the solo index warm and independent");

        std::vector<int32_t> changed = prompt;
        changed[3] = 999;   // same size and tail
        start_slot();
        init_slot(changed, pick, false, "an interior token mismatch rejects reuse");
        compare();

        start_slot();
        init_slot(prompt, 999, false, "a different first pick rejects reuse");
        compare();

        changed = prompt;
        changed.pop_back();
        start_slot();
        init_slot(changed, pick, false, "a different prompt length rejects reuse");
        compare();

        slot.sync(prompt.data(), prompt.size() - 1);
        reference.sync(prompt.data(), prompt.size() - 1);
        init_slot(prompt, pick, false, "a matching slot prefix extends without copying tables");
        compare();
    }
    {   // min_match < 3 clamps both min_match_ and max_match_ to at least 3
        SuffixDrafter d(1, 2, 1024);
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 10, 11, 12};
        d.append(doc.data(), doc.size());
        int32_t out[4] = {};
        check(d.propose(4, out) == 4 && out[0] == 13 && out[1] == 14 && d.last_match() == 3,
              "ctor clamps max_match_ to clamped min_match_");
    }
    {   // propose_series: constant layout + advancing integer, split-digit carry (digit_run), cycle-2, prompt_numbers
        std::vector<std::string> vocab(200);
        auto tok = [&](int32_t id, const std::string& s) { vocab[(size_t) id] = s; return id; };
        for (int d = 0; d < 10; ++d) tok(d, std::to_string(d));
        for (int v = 10; v < 50; ++v) tok(v, std::to_string(v));
        tok(100, "row"); tok(101, "="); tok(102, ","); tok(103, "val"); tok(104, ";"); tok(105, "\n");
        tok(106, "even"); tok(107, "odd"); tok(108, "id"); tok(109, ":");
        auto bytes = [&](int32_t id) -> std::string_view {
            return (id >= 0 && (size_t) id < vocab.size()) ? std::string_view(vocab[(size_t) id]) : std::string_view();
        };
        auto piece = [&](std::string_view s) -> int32_t {
            for (size_t id = 0; id < vocab.size(); ++id)
                if (!vocab[id].empty() && vocab[id] == s) return (int32_t) id;
            return -1;
        };

        // 1) Whole-number advancing counter + repeating 2-cycle ("even"/"odd")
        {
            SuffixDrafter d;
            const std::vector<int32_t> doc = {
                100, 101, 10, 102, 103, 101, 106, 104, 105,
                100, 101, 11, 102, 103, 101, 107, 104, 105,
                100, 101, 12, 102, 103, 101, 106, 104, 105,
                100, 101, 13, 102, 103, 101, 107, 104, 105,
            };
            d.append(doc.data(), doc.size());
            int32_t out[18] = {};
            const int k = d.propose_series(doc.size(), 18, out, bytes, piece, false);
            check(k == 18 && out[2] == 14 && out[6] == 106 && out[11] == 15 && out[15] == 107,
                  "propose_series advances counter and tracks 2-cycle");
        }
        // 2) Split-digit fixed-width counter with carry: 17, 18, 19 -> 20, 21
        {
            SuffixDrafter d;
            const std::vector<int32_t> doc = {
                108, 109, 1, 7, 102, 103, 101, 104, 105,
                108, 109, 1, 8, 102, 103, 101, 104, 105,
                108, 109, 1, 9, 102, 103, 101, 104, 105,
            };
            d.append(doc.data(), doc.size());
            int32_t out[18] = {};
            const int k = d.propose_series(doc.size(), 18, out, bytes, piece, false);
            check(k == 18 && out[2] == 2 && out[3] == 0 && out[11] == 2 && out[12] == 1,
                  "propose_series digit_run handles carry 19->20->21");
        }
        // 3) prompt_numbers follows an irregular list in the prompt
        {
            SuffixDrafter d;
            const std::vector<int32_t> prompt = {12, 102, 15, 102, 23, 102, 42, 105};
            const std::vector<int32_t> gen = {
                108, 109, 12, 102, 103, 101, 104, 105,
                108, 109, 15, 102, 103, 101, 104, 105,
                108, 109, 23, 102, 103, 101, 104, 105,
            };
            d.append(prompt.data(), prompt.size());
            d.append(gen.data(), gen.size());
            int32_t out[8] = {};
            const int k = d.propose_series(gen.size(), 8, out, bytes, piece, true);
            check(k == 8 && out[2] == 42, "propose_series follows unambiguous prompt number list");
        }
        // 4) Split-digit carry width growth (97, 98, 99 -> 100) does not fall through to "910"
        {
            SuffixDrafter d;
            const std::vector<int32_t> doc = {
                108, 109, 9, 7, 102, 103, 101, 104, 105,
                108, 109, 9, 8, 102, 103, 101, 104, 105,
                108, 109, 9, 9, 102, 103, 101, 104, 105,
            };
            d.append(doc.data(), doc.size());
            int32_t out[18] = {};
            const int k = d.propose_series(doc.size(), 18, out, bytes, piece, false);
            check(k == 0, "propose_series digit_run stops on width-growth carry 99->100");
        }
    }
    {   // index_prompt_views: line-number-stripped and JSON-escaped matching
        static char byte_table[256];
        for (int i = 0; i < 256; ++i) byte_table[i] = (char) i;
        auto bytes = [](int32_t id) -> std::string_view {
            if (id < 0 || id >= 256) return {};
            return {&byte_table[id], 1};
        };
        auto encode = [](std::string_view s, std::vector<int32_t>& out) -> bool {
            out.clear();
            out.reserve(s.size());
            for (unsigned char c : s) out.push_back((int32_t) c);
            return true;
        };
        auto append_str = [](SuffixDrafter& d, std::string_view s) {
            std::vector<int32_t> ids;
            for (unsigned char c : s) ids.push_back((int32_t) c);
            d.append(ids.data(), ids.size());
        };
        auto to_str = [](const int32_t* ids, int n) {
            std::string s;
            for (int i = 0; i < n; ++i) s.push_back((char) ids[i]);
            return s;
        };

        // 1) Numbered listing (`10|...`, `11|...`, `12|...`) -> unnumbered code output
        {
            SuffixDrafter d;
            append_str(d, "10|int foo(int x) {\n11|    return x + 1;\n12|}\n");
            d.index_prompt_views(bytes, encode);
            // Output starts unnumbered: "int foo(int x) {\n"
            append_str(d, "int foo(int x) {\n");
            int32_t out[32] = {};
            const int k = d.propose(32, out);
            check(k > 0 && to_str(out, k) == "    return x + 1;\n}\n",
                  "line-number-stripped pipe prefix matches unnumbered code");
            check(d.last_match() >= 17, "line-number-stripped match length covers whole prefix");

            // Also check propose_after
            std::vector<int32_t> extra;
            for (unsigned char c : std::string_view("    return")) extra.push_back((int32_t) c);
            int m = 0;
            const int k2 = d.propose_after(extra.data(), extra.size(), 16, out, &m);
            check(k2 > 0 && to_str(out, k2).rfind(" x + 1;\n}\n", 0) == 0,
                  "propose_after matches line-number-stripped view");

            // reset() clears auxiliary index too
            d.reset();
            append_str(d, "int foo(int x) {\n");
            check(d.propose(16, out) == 0, "reset clears auxiliary prompt views");
        }

        // 2) `cat -n` tab format + `grep -n` colon format + padded ` | ` format
        {
            SuffixDrafter d;
            append_str(d, "   1\talpha_one();\n   2\tbeta_two();\n");
            d.append(256);   // control token boundary
            append_str(d, "100:gamma_three();\n101:delta_four();\n");
            d.append(256);
            append_str(d, " 5 | epsilon_five();\n 6 | zeta_six();\n");
            d.index_prompt_views(bytes, encode);

            append_str(d, "alpha_one();\n");
            int32_t out[32] = {};
            int k = d.propose(32, out);
            check(k > 0 && to_str(out, k).rfind("beta_two();\n", 0) == 0, "tab line-number prefix stripped");

            d.append(256);
            append_str(d, "gamma_three();\n");
            k = d.propose(32, out);
            check(k > 0 && to_str(out, k).rfind("delta_four();\n", 0) == 0, "colon line-number prefix stripped");

            d.append(256);
            append_str(d, "epsilon_five();\n");
            k = d.propose(32, out);
            check(k > 0 && to_str(out, k).rfind("zeta_six();\n", 0) == 0, "padded pipe line-number prefix stripped");
        }

        // 3) JSON-escaped output matching raw prompt code AND numbered prompt code
        {
            SuffixDrafter d;
            append_str(d, "if (s == \"ok\") {\n\treturn 42;\n}\n");
            d.index_prompt_views(bytes, encode);
            append_str(d, "{\"code\": \"if (s == \\\"ok\\\") {\\n");
            int32_t out[32] = {};
            const int k = d.propose(32, out);
            check(k > 0 && to_str(out, k) == "\\treturn 42;\\n}\\n",
                  "JSON-escaped view matches raw prompt code");
        }
        {
            SuffixDrafter d;
            append_str(d, "1|const char* msg = \"hi\";\n2|return msg;\n");
            d.index_prompt_views(bytes, encode);
            append_str(d, "\"const char* msg = \\\"hi\\\";\\n");
            int32_t out[32] = {};
            const int k = d.propose(32, out);
            check(k > 0 && to_str(out, k) == "return msg;\\n",
                  "JSON-escaped stripped view matches numbered prompt code");
        }

        // 4) UTF-8 arrow (`\u2192`) line-number prefix (Claude Code / `cat -n` format),
        //    non-monotonic numeric prefix rejection, and back-to-back file resets.
        {
            SuffixDrafter d;
            append_str(d, "     1\xE2\x86\x92" "void arrow_one();\n     2\xE2\x86\x92" "void arrow_two();\n");
            d.index_prompt_views(bytes, encode);

            append_str(d, "void arrow_one();\n");
            int32_t out[32] = {};
            const int k = d.propose(32, out);
            check(k > 0 && to_str(out, k).rfind("void arrow_two();\n", 0) == 0,
                  "UTF-8 arrow line-number prefix stripped");
        }
        {
            SuffixDrafter d;
            append_str(d, "10: year_one();\n25: year_two();\n1999: year_three();\n");
            d.index_prompt_views(bytes, encode);

            append_str(d, "year_one();\n");
            int32_t out[32] = {};
            const int k = d.propose(32, out);
            check(k > 0 && to_str(out, k).rfind("25:", 0) == 0,
                  "non-monotonic numeric prefixes are not stripped into auxiliary views");
        }
        {
            SuffixDrafter d;
            append_str(d, "1\xE2\x86\x92" "file_a1();\n2\xE2\x86\x92" "file_a2();\n"
                          "1\xE2\x86\x92" "file_b1();\n2\xE2\x86\x92" "file_b2();\n");
            d.index_prompt_views(bytes, encode);

            append_str(d, "file_a1();\n");
            int32_t out[32] = {};
            int k = d.propose(32, out);
            check(k > 0 && to_str(out, k) == "file_a2();\n",
                  "back-to-back numbered files: first file stops cleanly at line reset");

            d.append(256);
            append_str(d, "file_b1();\n");
            k = d.propose(32, out);
            check(k > 0 && to_str(out, k) == "file_b2();\n",
                  "back-to-back numbered files: second file indexed after line reset");
        }
    }
    {   // lookup_rows: greedy-only extension beyond neural draft width, bounded by room & constraints
        using S = SuffixDrafter;
        check(S::lookup_rows(4, 32, 100, true, false) == 32, "a lookup can fill the verifier beyond a short neural chain");
        check(S::lookup_rows(4, 32, 100, false, false) == 4, "sampled continuations keep the normal width");
        check(S::lookup_rows(4, 32, 9, true, false) == 9, "a copied tail respects the remaining output budget");
        check(S::lookup_rows(4, 32, 4, true, false) == 4, "a KV boundary keeps the normal width");
        check(S::lookup_rows(4, 32, 32, true, true) == 4, "constrained requests keep the normal width");
        check(S::lookup_rows(1, 1, 100, true, false) == 1, "disabled drafting stays disabled");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int run_suffix_drafter_test() {
    unit_tests();
    return g_fail ? 1 : 0;
}
