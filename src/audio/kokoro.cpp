// src/audio/kokoro.cpp - Kokoro-82M (StyleTTS2 + iSTFTNet, 24kHz) foundations.
#include "basalt/audio/kokoro.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::audio {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

struct VocabEntry {
    uint32_t cp;
    int32_t id;
};

// Standard 178-entry Kokoro-82M / StyleTTS2 IPA phoneme vocabulary (0 is BOS/EOS/pad).
constexpr VocabEntry kKokoroVocab[] = {
    {0x003B, 1},   // ;
    {0x003A, 2},   // :
    {0x002C, 3},   // ,
    {0x002E, 4},   // .
    {0x0021, 5},   // !
    {0x003F, 6},   // ?
    {0x00A1, 7},   // inverted !
    {0x00BF, 8},   // inverted ?
    {0x2014, 9},   // em-dash separator in Kokoro IPA vocab
    {0x2026, 10},  // ellipsis
    {0x0022, 11},  // "
    {0x00AB, 12},  // left guillemet
    {0x00BB, 13},  // right guillemet
    {0x201C, 14},  // left double quote
    {0x201D, 15},  // right double quote
    {0x0020, 16},  // space
    {0x0041, 17},  // A
    {0x0042, 18},  // B
    {0x0043, 19},  // C
    {0x0044, 20},  // D
    {0x0045, 21},  // E
    {0x0046, 22},  // F
    {0x0047, 23},  // G
    {0x0048, 24},  // H
    {0x0049, 25},  // I
    {0x004A, 26},  // J
    {0x004B, 27},  // K
    {0x004C, 28},  // L
    {0x004D, 29},  // M
    {0x004E, 30},  // N
    {0x004F, 31},  // O
    {0x0050, 32},  // P
    {0x0051, 33},  // Q
    {0x0052, 34},  // R
    {0x0053, 35},  // S
    {0x0054, 36},  // T
    {0x0055, 37},  // U
    {0x0056, 38},  // V
    {0x0057, 39},  // W
    {0x0058, 40},  // X
    {0x0059, 41},  // Y
    {0x005A, 42},  // Z
    {0x0061, 43},  // a
    {0x0062, 44},  // b
    {0x0063, 45},  // c
    {0x0064, 46},  // d
    {0x0065, 47},  // e
    {0x0066, 48},  // f
    {0x0067, 49},  // g
    {0x0068, 50},  // h
    {0x0069, 51},  // i
    {0x006A, 52},  // j
    {0x006B, 53},  // k
    {0x006C, 54},  // l
    {0x006D, 55},  // m
    {0x006E, 56},  // n
    {0x006F, 57},  // o
    {0x0070, 58},  // p
    {0x0071, 59},  // q
    {0x0072, 60},  // r
    {0x0073, 61},  // s
    {0x0074, 62},  // t
    {0x0075, 63},  // u
    {0x0076, 64},  // v
    {0x0077, 65},  // w
    {0x0078, 66},  // x
    {0x0079, 67},  // y
    {0x007A, 68},  // z
    {0x0251, 69},  // alpha
    {0x0250, 70},  // turned a
    {0x0252, 71},  // turned alpha
    {0x00E6, 72},  // ae
    {0x03B2, 73},  // beta
    {0x0254, 74},  // open o
    {0x0255, 75},  // curly-tail c
    {0x00E7, 76},  // c cedilla
    {0x0256, 77},  // retroflex d
    {0x00F0, 78},  // eth
    {0x02A4, 79},  // dezh
    {0x0259, 80},  // schwa
    {0x025A, 81},  // rhotic schwa
    {0x025B, 82},  // open e
    {0x025C, 83},  // reversed open e
    {0x025D, 84},  // rhotic reversed open e
    {0x025E, 85},  // closed reversed open e
    {0x025F, 86},  // dotless j with stroke
    {0x0261, 87},  // script g
    {0x0265, 88},  // turned h
    {0x0266, 89},  // h with hook
    {0x0268, 90},  // barred i
    {0x026A, 91},  // small capital i
    {0x029D, 92},  // curly-tail j
    {0x026D, 93},  // retroflex l
    {0x026E, 94},  // lezh
    {0x026F, 95},  // turned m
    {0x0270, 96},  // turned m with long leg
    {0x014B, 97},  // eng
    {0x0273, 98},  // retroflex n
    {0x0272, 99},  // left-tail n
    {0x0274, 100}, // small capital n
    {0x00F8, 101}, // o with stroke
    {0x0275, 102}, // barred o
    {0x0278, 103}, // phi
    {0x03B8, 104}, // theta
    {0x0153, 105}, // oe
    {0x0279, 106}, // turned r
    {0x027E, 107}, // fish-hook r
    {0x027B, 108}, // turned r with hook
    {0x0280, 109}, // small capital r
    {0x0281, 110}, // inverted small capital r
    {0x027D, 111}, // r with tail
    {0x0282, 112}, // s with hook
    {0x0283, 113}, // esh
    {0x0288, 114}, // t with retroflex hook
    {0x02A7, 115}, // tesh
    {0x0289, 116}, // u bar
    {0x028A, 117}, // upsilon
    {0x028B, 118}, // v with hook
    {0x028C, 119}, // turned v
    {0x0263, 120}, // gamma
    {0x0264, 121}, // rams horn
    {0x03C7, 122}, // chi
    {0x028E, 123}, // turned y
    {0x0292, 124}, // ezh
    {0x0294, 125}, // glottal stop
    {0x02C8, 126}, // primary stress
    {0x02CC, 127}, // secondary stress
    {0x02D0, 128}, // length mark
    {0x02B0, 129}, // aspirated
    {0x02B2, 130}, // palatalized
    {0x02B7, 131}, // labialized
    {0x02BC, 132}, // ejective
    {0x02C0, 133}, // glottalized
    {0x02DE, 134}, // rhotic hook
    {0x0303, 135}, // combining tilde
    {0x0306, 136}, // combining breve
    {0x0329, 137}, // combining syllabic
    {0x032F, 138}, // combining inverted breve below
    {0x0361, 139}, // combining double inverted breve
    {0x2192, 140}, // rightwards arrow
    {0x2193, 141}, // downwards arrow
    {0x2197, 142}, // north east arrow
    {0x2198, 143}, // south east arrow
    {0x0253, 144}, // b with hook
    {0x0299, 145}, // small capital b
    {0x0257, 146}, // d with hook
    {0x0284, 147}, // dotless j with stroke and hook
    {0x0260, 148}, // g with hook
    {0x029B, 149}, // small capital g with hook
    {0x0267, 150}, // heng with hook
    {0x0127, 151}, // h with stroke
    {0x029C, 152}, // small capital h
    {0x026C, 153}, // l with belt
    {0x029F, 154}, // small capital l
    {0x0271, 155}, // m with hook
    {0x0276, 156}, // small capital oe
    {0x0298, 157}, // bilabial click
    {0x027A, 158}, // turned r with long leg
    {0x2C71, 159}, // v with right hook
    {0x0291, 160}, // z with curl
    {0x0290, 161}, // z with retroflex hook
    {0x02A6, 162}, // ts digraph
    {0x02A3, 163}, // dz digraph
    {0x02A5, 164}, // dz curl digraph
    {0x02A8, 165}, // tc curl digraph
    {0x02C7, 166}, // caron
    {0x02C6, 167}, // circumflex
    {0x02CB, 168}, // grave accent
    {0x02CA, 169}, // acute accent
    {0x02C9, 170}, // macron
    {0x02CD, 171}, // low macron
    {0x0325, 172}, // combining ring below
    {0x032A, 173}, // combining bridge below
    {0x031A, 174}, // combining left angle above
    {0x031C, 175}, // combining left half ring below
    {0x031D, 176}, // combining up tack below
    {0x031E, 177}, // combining down tack below
};

bool next_utf8_codepoint(const std::string& s, size_t& pos, uint32_t& cp_out) {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        cp_out = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            cp_out = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                     static_cast<uint32_t>(b1 & 0x3Fu);
            pos += 2;
            return true;
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            cp_out = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                     (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                     static_cast<uint32_t>(b2 & 0x3Fu);
            pos += 3;
            return true;
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            cp_out = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                     (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                     static_cast<uint32_t>(b3 & 0x3Fu);
            pos += 4;
            return true;
        }
    }
    // Skip invalid byte
    cp_out = 0xFFFDu;
    pos += 1;
    return true;
}

std::vector<double> make_periodic_hann(int n_fft) {
    std::vector<double> w(static_cast<size_t>(n_fft));
    for (int n = 0; n < n_fft; ++n) {
        w[static_cast<size_t>(n)] =
            0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft)));
    }
    return w;
}

}  // namespace

int32_t kokoro_vocab_lookup(uint32_t codepoint) {
    for (const VocabEntry& e : kKokoroVocab) {
        if (e.cp == codepoint) return e.id;
    }
    return -1;
}

std::vector<int32_t> kokoro_tokenize_phonemes(const std::string& phonemes, int vocab_size) {
    std::vector<int32_t> tokens;
    tokens.reserve(phonemes.size() + 2);
    tokens.push_back(kKokoroBosEosTokenId);

    size_t pos = 0;
    uint32_t cp = 0;
    while (next_utf8_codepoint(phonemes, pos, cp)) {
        const int32_t id = kokoro_vocab_lookup(cp);
        if (id > 0 && id < vocab_size) {
            tokens.push_back(id);
        }
    }

    tokens.push_back(kKokoroBosEosTokenId);
    return tokens;
}

std::vector<float> kokoro_select_style_vec(const float* voice_table, size_t num_entries,
                                           size_t phoneme_len, int style_dim) {
    if (!voice_table || num_entries == 0 || style_dim <= 0) {
        return {};
    }
    const size_t max_idx = std::min(kKokoroMaxStyleIndex, num_entries - 1);
    const size_t idx = std::min(phoneme_len, max_idx);
    const float* row = voice_table + idx * static_cast<size_t>(style_dim);
    return std::vector<float>(row, row + style_dim);
}

bool kokoro_stft_analyze(const float* pcm, size_t n_samples, int n_fft, int hop_size,
                         std::vector<float>& magnitude_out, std::vector<float>& phase_out,
                         int& n_frames_out, bool center) {
    if (!pcm || n_fft <= 0 || (n_fft % 2) != 0 || hop_size <= 0) {
        return false;
    }

    const int half = n_fft / 2;
    std::vector<double> padded;
    if (center) {
        padded.assign(n_samples + static_cast<size_t>(n_fft), 0.0);
        for (size_t i = 0; i < n_samples; ++i) {
            padded[static_cast<size_t>(half) + i] = static_cast<double>(pcm[i]);
        }
    } else {
        if (n_samples < static_cast<size_t>(n_fft)) {
            return false;
        }
        padded.resize(n_samples);
        for (size_t i = 0; i < n_samples; ++i) {
            padded[i] = static_cast<double>(pcm[i]);
        }
    }

    const int n_frames =
        static_cast<int>((padded.size() - static_cast<size_t>(n_fft)) / static_cast<size_t>(hop_size)) + 1;
    const int n_bins = half + 1;
    n_frames_out = n_frames;
    magnitude_out.assign(static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames), 0.0f);
    phase_out.assign(static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames), 0.0f);

    const std::vector<double> win = make_periodic_hann(n_fft);

    for (int t = 0; t < n_frames; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hop_size);
        for (int k = 0; k < n_bins; ++k) {
            double re = 0.0;
            double im = 0.0;
            const double freq = kTwoPi * static_cast<double>(k) / static_cast<double>(n_fft);
            for (int n = 0; n < n_fft; ++n) {
                const double xw = padded[base + static_cast<size_t>(n)] * win[static_cast<size_t>(n)];
                const double ang = freq * static_cast<double>(n);
                re += xw * std::cos(ang);
                im -= xw * std::sin(ang);
            }
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_frames) + static_cast<size_t>(t);
            magnitude_out[idx] = static_cast<float>(std::hypot(re, im));
            phase_out[idx] = static_cast<float>(std::atan2(im, re));
        }
    }

    return true;
}

bool kokoro_istft_synthesize(const float* magnitude, const float* phase, int n_frames,
                             int n_fft, int hop_size, std::vector<float>& pcm_out,
                             bool center) {
    if (!magnitude || !phase || n_frames <= 0 || n_fft <= 0 || (n_fft % 2) != 0 || hop_size <= 0) {
        return false;
    }

    const int half = n_fft / 2;
    const int n_bins = half + 1;
    const size_t full_len =
        static_cast<size_t>(n_frames - 1) * static_cast<size_t>(hop_size) + static_cast<size_t>(n_fft);

    std::vector<double> ola(full_len, 0.0);
    std::vector<double> win_sq(full_len, 0.0);
    const std::vector<double> win = make_periodic_hann(n_fft);

    std::vector<double> re_k(static_cast<size_t>(n_bins));
    std::vector<double> im_k(static_cast<size_t>(n_bins));

    for (int t = 0; t < n_frames; ++t) {
        for (int k = 0; k < n_bins; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_frames) + static_cast<size_t>(t);
            const double m = static_cast<double>(magnitude[idx]);
            const double p = static_cast<double>(phase[idx]);
            if (!std::isfinite(m) || !std::isfinite(p)) {
                return false;
            }
            re_k[static_cast<size_t>(k)] = m * std::cos(p);
            im_k[static_cast<size_t>(k)] = m * std::sin(p);
        }

        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hop_size);
        for (int n = 0; n < n_fft; ++n) {
            // Conjugate-symmetric real inverse DFT:
            // x[n] = (1/N) * (Re(X[0]) + (-1)^n Re(X[N/2]) + 2 * sum_{k=1..N/2-1} Re(X[k] * exp(+i*2pi*k*n/N)))
            double acc = re_k[0];
            if ((n & 1) == 0) {
                acc += re_k[static_cast<size_t>(half)];
            } else {
                acc -= re_k[static_cast<size_t>(half)];
            }
            const double base_ang = kTwoPi * static_cast<double>(n) / static_cast<double>(n_fft);
            for (int k = 1; k < half; ++k) {
                const double ang = base_ang * static_cast<double>(k);
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                acc += 2.0 * (re_k[static_cast<size_t>(k)] * c - im_k[static_cast<size_t>(k)] * s);
            }
            const double sample = acc / static_cast<double>(n_fft);
            const double w = win[static_cast<size_t>(n)];
            ola[base + static_cast<size_t>(n)] += sample * w;
            win_sq[base + static_cast<size_t>(n)] += w * w;
        }
    }

    for (size_t i = 0; i < full_len; ++i) {
        if (win_sq[i] > 1e-8) {
            ola[i] /= win_sq[i];
        }
    }

    if (center) {
        const size_t trim = static_cast<size_t>(half);
        if (full_len <= 2 * trim) {
            pcm_out.clear();
            return true;
        }
        const size_t out_len = full_len - 2 * trim;
        pcm_out.resize(out_len);
        for (size_t i = 0; i < out_len; ++i) {
            pcm_out[i] = static_cast<float>(ola[trim + i]);
        }
    } else {
        pcm_out.resize(full_len);
        for (size_t i = 0; i < full_len; ++i) {
            pcm_out[i] = static_cast<float>(ola[i]);
        }
    }

    return true;
}

}  // namespace basalt::audio
