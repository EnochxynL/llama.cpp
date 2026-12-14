// Minimal example: feed caller-supplied positions to a vision encoder.
//
// Some encoders take the spatio-temporal coordinate of every patch as an input,
// because the pixels they receive are not in source order (for example a canvas
// packed from selected patches of several video frames). This example shows how
// to hand such coordinates over with mtmd_bitmap_set_positions().
//
// The positions file is a flat binary, native endianness:
//     int32 n_dims, int32 n_patches, then n_dims * n_patches int32
// laid out as n_dims blocks of n_patches values, which is the layout the
// encoder graphs already use for their default positions.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct example_params {
    std::string model;
    std::string mmproj;
    std::vector<std::string> images;
    std::vector<std::string> positions; // parallel to images, may be empty
    std::vector<std::string> parts;     // parallel to images, may be empty
    std::string prompt;
    int n_predict = 128;
    int n_ctx     = 8192;
    int n_batch   = 2048;
    int n_gpu_layers = 0;
    int n_threads = 4;
    float temp = 0.7f; // <= 0 selects greedy
    bool raw_prompt = true;  // false: apply the chat template (not used by default)
    bool print_prompt = false;
    bool markers_in_prompt = false; // the prompt already contains media markers
};

static void print_usage(const char * argv0) {
    printf("usage: %s -m model.gguf --mmproj mmproj.gguf --image a.jpg[,b.jpg] "
           "[--image-positions a.pos.bin[,b.pos.bin]] -p PROMPT [-n N] [-ngl N]\n", argv0);
}

static bool parse_args(int argc, char ** argv, example_params & p) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", what);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-m") { p.model = next("-m"); }
        else if (a == "--mmproj") { p.mmproj = next("--mmproj"); }
        else if (a == "--image") {
            const std::string v = next("--image");
            size_t pos = 0;
            while (true) {
                const size_t comma = v.find(',', pos);
                p.images.push_back(v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a == "--image-parts") {
            const std::string v = next("--image-parts");
            size_t pos = 0;
            while (true) {
                const size_t comma = v.find(',', pos);
                p.parts.push_back(v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a == "--image-positions") {
            const std::string v = next("--image-positions");
            size_t pos = 0;
            while (true) {
                const size_t comma = v.find(',', pos);
                p.positions.push_back(v.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a == "-p") { p.prompt = next("-p"); }
        else if (a == "-n") { p.n_predict = atoi(next("-n")); }
        else if (a == "-c") { p.n_ctx = atoi(next("-c")); }
        else if (a == "-b") { p.n_batch = atoi(next("-b")); }
        else if (a == "-ngl") { p.n_gpu_layers = atoi(next("-ngl")); }
        else if (a == "-t") { p.n_threads = atoi(next("-t")); }
        else if (a == "--temp") { p.temp = (float) atof(next("--temp")); }
        else if (a == "--chat-template") { p.raw_prompt = false; }
        else if (a == "--print-prompt") { p.print_prompt = true; }
        else if (a == "--markers-in-prompt") { p.markers_in_prompt = true; }
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); exit(0); }
        else { fprintf(stderr, "error: unknown argument %s\n", a.c_str()); return false; }
    }
    if (p.model.empty() || p.mmproj.empty() || p.images.empty() || p.prompt.empty()) {
        print_usage(argv[0]);
        return false;
    }
    if (!p.positions.empty() && p.positions.size() != p.images.size()) {
        fprintf(stderr, "error: --image-positions needs one entry per --image\n");
    }
    if (!p.parts.empty() && p.parts.size() != p.images.size()) {
        fprintf(stderr, "error: --image-parts needs one entry per --image\n");
        return false;
    }
    return true;
}

// text parts file: one "<n_tokens>\t<text>" line per part, the text may be empty
static bool load_text_parts(const std::string & path,
        std::vector<mtmd_bitmap_text_part> & parts, std::vector<std::string> & texts) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "error: cannot open text parts file %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        const size_t tab = line.find('\t');
        const int n = atoi(line.substr(0, tab).c_str());
        if (n <= 0) {
            fprintf(stderr, "error: bad token count in %s: %s\n", path.c_str(), line.c_str());
            return false;
        }
        texts.push_back(tab == std::string::npos ? std::string() : line.substr(tab + 1));
        parts.push_back(mtmd_bitmap_text_part{n, texts.back().c_str()});
    }
    return !parts.empty();
}

// returns false when the file cannot be read; the caller decides whether that is fatal
static bool load_positions(const std::string & path, std::vector<int32_t> & data, int32_t & n_dims, int32_t & n_patches) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "error: cannot open positions file %s\n", path.c_str());
        return false;
    }
    int32_t hdr[2] = {0, 0};
    if (!f.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
        fprintf(stderr, "error: truncated positions header in %s\n", path.c_str());
        return false;
    }
    n_dims = hdr[0];
    n_patches = hdr[1];
    if (n_dims <= 0 || n_patches <= 0) {
        fprintf(stderr, "error: invalid positions header in %s (n_dims=%d, n_patches=%d)\n",
                path.c_str(), n_dims, n_patches);
        return false;
    }
    data.resize((size_t) n_dims * n_patches);
    if (!f.read(reinterpret_cast<char *>(data.data()), (std::streamsize) data.size() * sizeof(int32_t))) {
        fprintf(stderr, "error: truncated positions data in %s\n", path.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    example_params p;
    if (!parse_args(argc, argv, p)) {
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = p.n_gpu_layers;

    llama_model * model = llama_model_load_from_file(p.model.c_str(), mparams);
    if (model == nullptr) {
        fprintf(stderr, "error: failed to load model %s\n", p.model.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = p.n_ctx;
    cparams.n_batch  = p.n_batch;
    cparams.n_ubatch = p.n_batch;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (lctx == nullptr) {
        fprintf(stderr, "error: failed to create context\n");
        return 1;
    }

    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu       = p.n_gpu_layers > 0;
    vparams.n_threads     = p.n_threads;
    vparams.print_timings = true;
    vparams.media_marker  = mtmd_default_marker();

    mtmd_context * mctx = mtmd_init_from_file(p.mmproj.c_str(), model, vparams);
    if (mctx == nullptr) {
        fprintf(stderr, "error: failed to load mmproj %s\n", p.mmproj.c_str());
        return 1;
    }

    std::vector<mtmd_bitmap *> bitmaps;
    std::vector<std::vector<int32_t>> pos_storage; // keeps the data alive until tokenize()

    for (size_t i = 0; i < p.images.size(); i++) {
        const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        mtmd_helper_bitmap_wrapper res = mtmd_helper_bitmap_init_from_file(mctx, p.images[i].c_str(), false, opt);
        if (res.bitmap == nullptr) {
            fprintf(stderr, "error: failed to load image %s\n", p.images[i].c_str());
            return 1;
        }
        if (!p.positions.empty() && !p.positions[i].empty()) {
            pos_storage.emplace_back();
            int32_t n_dims = 0, n_patches = 0;
            if (!load_positions(p.positions[i], pos_storage.back(), n_dims, n_patches)) {
                return 1;
            }
            const mtmd_positions pos{n_dims, n_patches, pos_storage.back().data()};
            mtmd_bitmap_set_positions(res.bitmap, &pos);
            printf("[info] %s: %d dims x %d patches\n", p.positions[i].c_str(), n_dims, n_patches);
        }
        if (!p.parts.empty() && !p.parts[i].empty()) {
            std::vector<mtmd_bitmap_text_part> parts;
            std::vector<std::string> texts;
            if (!load_text_parts(p.parts[i], parts, texts)) {
                return 1;
            }
            mtmd_bitmap_set_text_parts(res.bitmap, parts.data(), parts.size());
            printf("[info] %s: %zu text parts\n", p.parts[i].c_str(), parts.size());
        }
        bitmaps.push_back(res.bitmap);
    }

    // media markers belong to the user message, so the assistant turn stays last
    std::string user_text = p.prompt;
    if (!p.markers_in_prompt) {
        for (size_t i = 0; i < bitmaps.size(); i++) {
            user_text += " ";
            user_text += mtmd_default_marker();
        }
    }

    std::string prompt = user_text;
    bool templated = false;
    if (!p.raw_prompt) {
        // apply the model's chat template so the prompt matches how the model was tuned
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl != nullptr) {
            llama_chat_message msg[1] = {{"user", user_text.c_str()}};
            std::vector<char> buf(2 * (user_text.size() + 64) + 4096);
            int32_t n = llama_chat_apply_template(tmpl, msg, 1, true, buf.data(), (int32_t) buf.size());
            if (n > (int32_t) buf.size()) {
                buf.resize(n);
                n = llama_chat_apply_template(tmpl, msg, 1, true, buf.data(), (int32_t) buf.size());
            }
            if (n > 0) {
                prompt.assign(buf.data(), (size_t) n);
                templated = true;
            }
        }
    }
    if (p.print_prompt) {
        printf("[debug] prompt (%zu bytes): ", prompt.size());
        for (size_t k = 0; k < prompt.size() && k < 300; k++) {
            const unsigned char c = (unsigned char) prompt[k];
            if (c >= 32 && c < 127) printf("%c", c); else printf("\\x%02x", c);
        }
        printf("\n");
    }

    const mtmd_input_text text{prompt.c_str(), prompt.size(), !templated, true};
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const int32_t rc = mtmd_tokenize(mctx, chunks, &text, bitmaps.data(), bitmaps.size());
    if (rc != 0) {
        fprintf(stderr, "error: mtmd_tokenize failed (%d)\n", rc);
        return 1;
    }

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mctx, lctx, chunks, n_past, 0, p.n_batch, true, &n_past) != 0) {
        fprintf(stderr, "error: failed to evaluate the prompt\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (p.temp > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(p.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    }

    printf("\n");
    for (int i = 0; i < p.n_predict; i++) {
        const llama_token id = llama_sampler_sample(smpl, lctx, -1);
        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }
        char buf[256];
        const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n > 0) {
            fwrite(buf, 1, (size_t) n, stdout);
            fflush(stdout);
        }
        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(&id), 1);
        if (llama_decode(lctx, batch) != 0) {
            fprintf(stderr, "\nerror: llama_decode failed\n");
            break;
        }
    }
    printf("\n");

    llama_sampler_free(smpl);
    mtmd_input_chunks_free(chunks);
    for (auto * b : bitmaps) {
        mtmd_bitmap_free(b);
    }
    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
