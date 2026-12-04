// 使用 PyTorch 自带的 x86 数学函数复现原云端 CPU 的 FP32 正态初噪。
// 输入是 torch.rand 的连续均匀随机数。每 16 个数按原实现拆成两组。
#include <cstdio>
#include <ATen/native/cpu/avx_mathfun.h>

int main() {
    float x[16];
    while (std::fread(x, sizeof(float), 16, stdin) == 16) {
        auto u = _mm256_sub_ps(_mm256_set1_ps(1), _mm256_loadu_ps(x));
        auto radius = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2), log256_ps(u)));
        auto theta = _mm256_mul_ps(_mm256_set1_ps(6.283185307179586f), _mm256_loadu_ps(x + 8));
        __m256 sine, cosine;
        sincos256_ps(theta, &sine, &cosine);
        _mm256_storeu_ps(x, _mm256_mul_ps(radius, cosine));
        _mm256_storeu_ps(x + 8, _mm256_mul_ps(radius, sine));
        std::fwrite(x, sizeof(float), 16, stdout);
    }
}
