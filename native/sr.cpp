#include <ATen/ATen.h>
#include <ATen/DeviceAccelerator.h>
#include <c10/core/InferenceMode.h>
#include <cmath>
#include <unordered_map>
using at::Tensor;
using std::string;
constexpr auto BF = at::kBFloat16;
constexpr auto FP8 = at::kFloat8_e4m3fn;
namespace at::cuda
{
__declspec(dllimport) int warp_size();
}
extern "C" int ada(void *, void *, void *, void *, void *, void *);
extern "C" int rms(void *, void *, void *);
extern "C" int quant(void *, void *, void *, int);

static void check(int err)
{
    TORCH_CHECK(!err, "CUDA launch error ", err);
}
static Tensor rope_table()
{
    auto f = at::empty({4096, 64, 2}, at::kFloat);
    float *p = f.data_ptr<float>();
    for (int i = 0; i < 4096; i++)
        for (int j = 0; j < 64; j++)
        {
            float a = j < 16 ? 0.f : (j < 40 ? i / 64 : i % 64) * std::pow(10000.f, -float((j - 16) % 24) / 24);
            *p++ = std::cos(a);
            *p++ = std::sin(a);
        }
    return f.cuda();
}

struct Model
{
    std::unordered_map<string, Tensor> data;
    Tensor rope = rope_table();

    Tensor get(const string &key)
    {
        auto it = data.find(key);
        TORCH_CHECK(it != data.end(), "Missing tensor ", key);
        return it->second;
    }
    bool full_precision = std::getenv("KANDINSKY_BF16") != nullptr;
    struct Activation
    {
        Tensor a, scale;
    };
    Tensor linear(const Tensor &x, string p, Activation *shared = nullptr)
    {
        auto w = get(p + ".weight");
        auto it = data.find(p + ".bias");
        Tensor b = it == data.end() ? Tensor() : it->second;
        if (w.scalar_type() != FP8)
            return at::linear(x, w, b);
        if (full_precision)
        {
            // Expand FP8 weights just once, preserving BF16 activation precision.
            auto dense = (w.to(at::kFloat) * get(p + ".weight_scale")).to(BF);
            data[p + ".weight"] = dense;
            return at::linear(x, dense, b);
        }
        Activation local;
        auto &[a, scale] = shared ? *shared : local;
        if (!a.defined())
        {
            TORCH_CHECK(x.is_contiguous() && x.scalar_type() == BF && x.numel() % 256 == 0 && x.numel() <= INT_MAX);
            scale = at::empty({}, x.options().dtype(at::kFloat));
            a = at::empty_like(x, FP8);
            check(quant(x.data_ptr(), a.data_ptr(), scale.data_ptr(), int(x.numel())));
        }
        return at::_scaled_mm(a, w.t(), scale, get(p + ".weight_scale"),
                              b.defined() ? std::make_optional(b) : std::nullopt, std::nullopt, BF, true);
    }
    Tensor conv(Tensor x, string p, int stride = 1)
    {
        auto w = get(p + ".weight");
        int pad = stride == 1 ? w.size(2) / 2 : 0;
        return at::conv2d(x, w, get(p + ".bias"), {stride, stride}, {pad, pad});
    }
    Tensor norm(Tensor x, string p)
    {
        return at::group_norm(x, 32, get(p + ".weight"), get(p + ".bias"), 1e-6);
    }
    Tensor res(Tensor x, string p)
    {
        auto y = conv(at::silu(norm(x, p + ".norm1")), p + ".conv1");
        y = conv(at::silu(norm(y, p + ".norm2")), p + ".conv2");
        return y.add_(x.size(1) == y.size(1) ? x : conv(x, p + ".conv_shortcut"));
    }
    Tensor mid(Tensor x, string p)
    {
        x = res(x, p + ".resnets.0");
        auto a = p + ".attentions.0";
        auto z = norm(x, a + ".group_norm").flatten(2).transpose(1, 2);
        auto proj = [&](string name) { return linear(z, a + ".to_" + name).unsqueeze(1); };
        auto y = at::scaled_dot_product_attention(proj("q"), proj("k"), proj("v"));
        y = linear(y.squeeze(1), a + ".to_out.0").transpose(1, 2).reshape_as(x);
        return res(x + y, p + ".resnets.1");
    }
    Tensor vae(Tensor x, bool enc)
    {
        string p = enc ? "encoder" : "decoder";
        x = conv(x, p + ".conv_in");
        if (!enc)
            x = mid(x, p + ".mid_block");
        for (int i = 0; i < 4; i++)
        {
            string b = p + (enc ? ".down_blocks." : ".up_blocks.") + std::to_string(i);
            for (int j = 0; j < (enc ? 2 : 3); j++)
                x = res(x, b + ".resnets." + std::to_string(j));
            if (i == 3)
                break;
            if (enc)
                x = conv(at::constant_pad_nd(x, {0, 1, 0, 1}), b + ".downsamplers.0.conv", 2);
            else
                x = conv(at::upsample_nearest2d(x, {2 * x.size(2), 2 * x.size(3)}), b + ".upsamplers.0.conv");
        }
        if (enc)
            x = mid(x, p + ".mid_block");
        return conv(at::silu(norm(x, p + ".conv_norm_out")), p + ".conv_out");
    }

    Tensor dit(Tensor z, int factor)
    {
        // Input patch order is (dy,dx,c), output is (c,dy,dx).
        auto patches = z.view({1, 16, 64, 2, 64, 2}).permute({0, 2, 4, 3, 5, 1}).reshape({4096, 64});
        auto x = linear(patches.to(BF), "visual_embeddings.in_layer").contiguous();
        TORCH_CHECK(x.sizes() == at::IntArrayRef({4096, 2560}) && x.scalar_type() == BF);
        auto y = at::empty_like(x);
        auto out = get("out_layer.modulation.table");
        int rows = out.size(0);
        TORCH_CHECK(rows == 19 || rows == 26);
        int row = (factor == 2 ? 5 : 12) + rows - 19;
        Tensor prev, gate;
        auto modulate = [&](Tensor m, Tensor bias = Tensor()) {
            TORCH_CHECK(m.is_contiguous() && m.scalar_type() == at::kFloat && m.numel() >= 5120);
            if (prev.defined())
                TORCH_CHECK(prev.is_contiguous() && prev.sizes() == x.sizes() && prev.scalar_type() == BF);
            if (bias.defined())
                TORCH_CHECK(bias.is_contiguous() && bias.numel() == 2560 && bias.scalar_type() == at::kFloat);
            check(ada(x.data_ptr(), y.data_ptr(), m.data_ptr(), prev.defined() ? prev.data_ptr() : nullptr,
                      gate.defined() ? gate.data_ptr() : nullptr, bias.defined() ? bias.data_ptr() : nullptr));
        };
        for (int i = 0; i < 50; i++)
        {
            string p = "visual_transformer_blocks." + std::to_string(i);
            auto m = get(p + ".visual_modulation.table").select(0, row).view({9, 2560});
            modulate(m);
            string a = p + ".self_attention.";
            Activation shared;
            auto project = [&](string key) {
                auto t = linear(y, a + "to_" + key, &shared);
                TORCH_CHECK(t.is_contiguous() && t.sizes() == x.sizes() && t.scalar_type() == BF);
                if (key != "value")
                {
                    auto w = get(a + key + "_norm.weight");
                    TORCH_CHECK(w.numel() == 128 && w.scalar_type() == BF);
                    check(rms(t.data_ptr(), w.data_ptr(), rope.data_ptr()));
                }
                return t.view({1, 4096, 20, 128}).transpose(1, 2);
            };
            auto att = at::scaled_dot_product_attention(project("query"), project("key"), project("value"));
            prev = linear(att.transpose(1, 2).reshape({4096, 2560}).contiguous(), a + "out_layer");
            gate = m[2];
            modulate(m.narrow(0, 6, 3), get(p + ".xattn_bias_table").select(0, row));
            prev = linear(at::gelu(linear(y, p + ".feed_forward.in_layer")), p + ".feed_forward.out_layer");
            gate = m[8];
        }
        modulate(out.select(0, row));
        auto v = linear(y, "out_layer.out_layer").view({1, 64, 64, 16, 2, 2}).permute({0, 3, 1, 4, 2, 5}).reshape_as(z);
        return (z - v.to(at::kFloat) * (factor == 2 ? 0.15 : 0.244)) / 0.3611;
    }

    void run(const uint8_t *src, uint8_t *dst, int factor)
    {
        int n = 1024 / factor;
        auto x = at::from_blob((void *)src, {1, n, n, 3}, at::kByte).cuda().permute({0, 3, 1, 2});
        x = at::upsample_bicubic2d(x.to(at::kFloat) / 255., {1024, 1024}, false).clamp_(0, 1);
        auto z =
            vae((x * 2 - 1).to(BF).contiguous(at::MemoryFormat::ChannelsLast), true).narrow(1, 0, 16).to(at::kFloat) *
            0.3611;
        auto corrected = dit(z, factor).to(BF).contiguous(at::MemoryFormat::ChannelsLast);
        auto rgb = vae(corrected, false).permute({0, 2, 3, 1}).to(at::kFloat);
        TORCH_CHECK(at::isfinite(rgb).all().item<bool>(), "Non-finite decoder output");
        at::from_blob(dst, {1, 1024, 1024, 3}, at::kByte).copy_(((rgb + 1) * 127.5).round_().clamp_(0, 255));
    }
};

template <class F> int guarded(char *err, F f)
{
    try
    {
        c10::InferenceMode guard;
        f();
        return 0;
    }
    catch (const std::exception &e)
    {
        snprintf(err, 4096, "%s", e.what());
        return 1;
    }
}
extern "C" int sr_new(char *err, Model **m)
{
    return guarded(err, [&] {
        TORCH_CHECK(at::cuda::warp_size() == 32);
        *m = new Model();
    });
}
extern "C" void sr_free(Model *m)
{
    delete m;
    // Return the batch cache to other applications even while the GUI stays open.
    try { at::getDeviceAllocator(at::kCUDA)->emptyCache(); }
    catch (const std::exception &e) { fprintf(stderr, "%s\n", e.what()); }
}
extern "C" int sr_load(char *err, Model *m, const char *key, void *bytes, int dtype, const int64_t *shape, size_t rank)
{
    return guarded(err, [&] {
        auto t = at::from_blob(bytes, {shape, rank}, dtype == 0 ? BF : dtype == 1 ? at::kFloat : FP8).cuda();
        if (rank == 4)
            t = t.contiguous(at::MemoryFormat::ChannelsLast);
        TORCH_CHECK(m->data.emplace(key, t).second, "Duplicate tensor ", key);
    });
}
extern "C" int sr_run(char *err, Model *m, const uint8_t *src, uint8_t *dst, int factor)
{
    return guarded(err, [&] { m->run(src, dst, factor); });
}
