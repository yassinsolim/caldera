// src/audio/qwen3_tts.cpp - Qwen3-TTS (12Hz RVQ speech tokenizer & 24kHz codec decoder).
#include "basalt/audio/qwen3_tts.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::audio {

namespace {

void fill_deterministic(std::vector<float>& v, float scale, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(s >> 16) - 32768) / 32768.0f;
        v[i] = u * scale;
    }
}

Conv1DWeights make_synth_conv1d(int in_ch, int out_ch, int kernel, int groups,
                                float scale, uint32_t seed) {
    Conv1DWeights w;
    w.in_ch = in_ch;
    w.out_ch = out_ch;
    w.kernel = kernel;
    w.groups = groups;
    w.weight.resize(static_cast<size_t>(out_ch) * static_cast<size_t>(in_ch / groups) * static_cast<size_t>(kernel));
    w.bias.resize(static_cast<size_t>(out_ch));
    fill_deterministic(w.weight, scale, seed);
    fill_deterministic(w.bias, scale * 0.1f, seed + 17u);
    return w;
}

Conv1DWeights make_synth_conv_t1d(int in_ch, int out_ch, int kernel, float scale, uint32_t seed) {
    Conv1DWeights w;
    w.in_ch = in_ch;
    w.out_ch = out_ch;
    w.kernel = kernel;
    w.groups = 1;
    w.weight.resize(static_cast<size_t>(in_ch) * static_cast<size_t>(out_ch) * static_cast<size_t>(kernel));
    w.bias.resize(static_cast<size_t>(out_ch));
    fill_deterministic(w.weight, scale, seed);
    fill_deterministic(w.bias, scale * 0.1f, seed + 31u);
    return w;
}

}  // namespace

bool qwen3_tts_rvq_sum(const int32_t* codes, size_t n_frames, const float* const* codebooks,
                       const Qwen3TtsConfig& cfg, std::vector<float>& latents_out,
                       std::string& err) {
    if (!codes || n_frames == 0 || !codebooks) {
        err = "qwen3_tts_rvq_sum: invalid null input or zero frames";
        return false;
    }
    if (cfg.num_codebooks <= 0 || cfg.codebook_size <= 0 || cfg.latent_dim <= 0) {
        err = "qwen3_tts_rvq_sum: invalid Qwen3TtsConfig dimensions";
        return false;
    }
    for (int q = 0; q < cfg.num_codebooks; ++q) {
        if (!codebooks[q]) {
            err = "qwen3_tts_rvq_sum: null codebook pointer";
            return false;
        }
    }

    const size_t dim = static_cast<size_t>(cfg.latent_dim);
    latents_out.assign(dim * n_frames, 0.0f);

    for (size_t t = 0; t < n_frames; ++t) {
        for (int q = 0; q < cfg.num_codebooks; ++q) {
            const int32_t code = codes[t * static_cast<size_t>(cfg.num_codebooks) + static_cast<size_t>(q)];
            if (code < 0 || code >= cfg.codebook_size) {
                err = "qwen3_tts_rvq_sum: codebook index out of range";
                return false;
            }
            const float* emb = codebooks[q] + static_cast<size_t>(code) * dim;
            for (size_t d = 0; d < dim; ++d) {
                latents_out[d * n_frames + t] += emb[d];
            }
        }
    }

    return true;
}

bool qwen3_tts_rvq_sum(const std::vector<Qwen3TtsFrame>& frames,
                       const std::vector<std::vector<float>>& codebooks,
                       const Qwen3TtsConfig& cfg, std::vector<float>& latents_out,
                       std::string& err) {
    if (frames.empty()) {
        err = "qwen3_tts_rvq_sum: empty frame vector";
        return false;
    }
    if (static_cast<int>(codebooks.size()) != cfg.num_codebooks) {
        err = "qwen3_tts_rvq_sum: codebook count mismatch";
        return false;
    }
    const size_t expected_cb_elems =
        static_cast<size_t>(cfg.codebook_size) * static_cast<size_t>(cfg.latent_dim);
    std::vector<const float*> cb_ptrs(static_cast<size_t>(cfg.num_codebooks));
    for (int q = 0; q < cfg.num_codebooks; ++q) {
        if (codebooks[static_cast<size_t>(q)].size() < expected_cb_elems) {
            err = "qwen3_tts_rvq_sum: codebook table smaller than codebook_size * latent_dim";
            return false;
        }
        cb_ptrs[static_cast<size_t>(q)] = codebooks[static_cast<size_t>(q)].data();
    }

    std::vector<int32_t> flat_codes(frames.size() * static_cast<size_t>(cfg.num_codebooks));
    for (size_t t = 0; t < frames.size(); ++t) {
        for (int q = 0; q < cfg.num_codebooks && q < kQwen3TtsNumCodebooks; ++q) {
            flat_codes[t * static_cast<size_t>(cfg.num_codebooks) + static_cast<size_t>(q)] =
                frames[t].codec_tokens[q];
        }
    }
    return qwen3_tts_rvq_sum(flat_codes.data(), frames.size(), cb_ptrs.data(), cfg, latents_out, err);
}

void init_synthetic_qwen3_tts_weights(const Qwen3TtsConfig& cfg, Qwen3TtsDecoderWeights& out,
                                      int decoder_dim, float fill_scale) {
    uint32_t seed = 4242u;
    out.in_conv = make_synth_conv1d(cfg.latent_dim, decoder_dim, 7, 1, fill_scale, seed += 101u);

    out.blocks.clear();
    int cur_ch = decoder_dim;
    for (size_t b = 0; b < cfg.upsample_rates.size(); ++b) {
        const int r = cfg.upsample_rates[b];
        const int next_ch = std::max(8, cur_ch / 2);
        const int pad = r / 2;
        const int kernel = r + 2 * pad;  // ensures conv_transpose1d output length == len * r

        DecoderBlockWeights blk;
        blk.snake_alpha.assign(static_cast<size_t>(cur_ch), 1.0f);
        blk.up_conv = make_synth_conv_t1d(cur_ch, next_ch, kernel, fill_scale, seed += 101u);

        for (int dil : cfg.dilations) {
            ResidualUnitWeights ru;
            ru.snake1_alpha.assign(static_cast<size_t>(next_ch), 1.0f);
            ru.conv1 = make_synth_conv1d(next_ch, next_ch, 7, 1, fill_scale * 0.5f, seed += 101u);
            ru.snake2_alpha.assign(static_cast<size_t>(next_ch), 1.0f);
            ru.conv2 = make_synth_conv1d(next_ch, next_ch, 1, 1, fill_scale * 0.5f, seed += 101u);
            (void)dil;
            blk.res_units.push_back(std::move(ru));
        }

        out.blocks.push_back(std::move(blk));
        cur_ch = next_ch;
    }

    out.out_snake_alpha.assign(static_cast<size_t>(cur_ch), 1.0f);
    out.out_conv = make_synth_conv1d(cur_ch, 1, 7, 1, fill_scale, seed += 101u);
}

bool qwen3_tts_upsample_decode(const float* latents, size_t n_frames,
                               const Qwen3TtsDecoderWeights& weights, const Qwen3TtsConfig& cfg,
                               std::vector<float>& pcm_out, std::string& err) {
    if (!latents || n_frames == 0) {
        err = "qwen3_tts_upsample_decode: null latents or zero frames";
        return false;
    }
    if (weights.blocks.size() != cfg.upsample_rates.size()) {
        err = "qwen3_tts_upsample_decode: block count does not match upsample_rates";
        return false;
    }
    if (weights.in_conv.in_ch != cfg.latent_dim || weights.in_conv.out_ch <= 0 ||
        weights.in_conv.kernel <= 0) {
        err = "qwen3_tts_upsample_decode: invalid in_conv weights";
        return false;
    }

    int cur_ch = weights.in_conv.out_ch;
    int cur_len = static_cast<int>(n_frames);
    std::vector<float> cur(static_cast<size_t>(cur_ch) * static_cast<size_t>(cur_len));

    const int in_pad = (weights.in_conv.kernel - 1) / 2;
    snac_ops::conv1d(latents, cfg.latent_dim, cur_len, weights.in_conv.weight.data(),
                     weights.in_conv.bias.empty() ? nullptr : weights.in_conv.bias.data(),
                     cur_ch, weights.in_conv.kernel, 1, in_pad,
                     weights.in_conv.kernel - 1 - in_pad, 1, weights.in_conv.groups, cur.data());

    std::vector<float> tmp;
    std::vector<float> res_buf;
    std::vector<float> res_tmp;

    for (size_t b = 0; b < weights.blocks.size(); ++b) {
        const DecoderBlockWeights& blk = weights.blocks[b];
        const int stride = cfg.upsample_rates[b];
        if (stride <= 0 || static_cast<int>(blk.snake_alpha.size()) != cur_ch) {
            err = "qwen3_tts_upsample_decode: invalid decoder block dimensions";
            return false;
        }

        tmp.resize(cur.size());
        snac_ops::snake1d(cur.data(), blk.snake_alpha.data(), tmp.data(), cur_ch, cur_len);

        const int next_ch = blk.up_conv.out_ch;
        const int kernel = blk.up_conv.kernel;
        const int padding = (kernel - stride) / 2;
        const int next_len = (cur_len - 1) * stride - 2 * padding + kernel;
        if (next_ch <= 0 || next_len <= 0) {
            err = "qwen3_tts_upsample_decode: invalid conv_transpose1d output shape";
            return false;
        }

        cur.resize(static_cast<size_t>(next_ch) * static_cast<size_t>(next_len));
        snac_ops::conv_transpose1d(tmp.data(), cur_ch, cur_len, blk.up_conv.weight.data(),
                                   blk.up_conv.bias.empty() ? nullptr : blk.up_conv.bias.data(),
                                   next_ch, kernel, stride, padding, cur.data());
        cur_ch = next_ch;
        cur_len = next_len;

        for (size_t r = 0; r < blk.res_units.size(); ++r) {
            const ResidualUnitWeights& ru = blk.res_units[r];
            const int dil = r < cfg.dilations.size() ? cfg.dilations[r] : 1;
            res_buf.resize(cur.size());
            res_tmp.resize(cur.size());

            snac_ops::snake1d(cur.data(), ru.snake1_alpha.data(), res_tmp.data(), cur_ch, cur_len);
            const int k1 = ru.conv1.kernel;
            const int eff_k1 = (k1 - 1) * dil + 1;
            const int p1_l = (eff_k1 - 1) / 2;
            const int p1_r = (eff_k1 - 1) - p1_l;
            snac_ops::conv1d(res_tmp.data(), cur_ch, cur_len, ru.conv1.weight.data(),
                             ru.conv1.bias.empty() ? nullptr : ru.conv1.bias.data(),
                             cur_ch, k1, 1, p1_l, p1_r, dil, ru.conv1.groups, res_buf.data());

            snac_ops::snake1d(res_buf.data(), ru.snake2_alpha.data(), res_tmp.data(), cur_ch, cur_len);
            const int k2 = ru.conv2.kernel;
            const int p2_l = (k2 - 1) / 2;
            const int p2_r = (k2 - 1) - p2_l;
            snac_ops::conv1d(res_tmp.data(), cur_ch, cur_len, ru.conv2.weight.data(),
                             ru.conv2.bias.empty() ? nullptr : ru.conv2.bias.data(),
                             cur_ch, k2, 1, p2_l, p2_r, 1, ru.conv2.groups, res_buf.data());

            for (size_t i = 0; i < cur.size(); ++i) {
                cur[i] += res_buf[i];
            }
        }
    }

    if (static_cast<int>(weights.out_snake_alpha.size()) != cur_ch ||
        weights.out_conv.out_ch != 1 || weights.out_conv.kernel <= 0) {
        err = "qwen3_tts_upsample_decode: invalid output layer weights";
        return false;
    }

    tmp.resize(cur.size());
    snac_ops::snake1d(cur.data(), weights.out_snake_alpha.data(), tmp.data(), cur_ch, cur_len);

    pcm_out.resize(static_cast<size_t>(cur_len));
    const int out_pad = (weights.out_conv.kernel - 1) / 2;
    snac_ops::conv1d(tmp.data(), cur_ch, cur_len, weights.out_conv.weight.data(),
                     weights.out_conv.bias.empty() ? nullptr : weights.out_conv.bias.data(),
                     1, weights.out_conv.kernel, 1, out_pad,
                     weights.out_conv.kernel - 1 - out_pad, 1, weights.out_conv.groups, pcm_out.data());

    for (float& s : pcm_out) {
        s = std::isfinite(s) ? std::tanh(s) : 0.0f;
    }
    return true;
}

}  // namespace basalt::audio
