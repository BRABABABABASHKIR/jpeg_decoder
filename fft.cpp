#include "fft.h"

#include "fftw3.h"

#include <cmath>
#include <vector>

class DctCalculator::Impl {
public:
    Impl(size_t width, std::vector<double> *input, std::vector<double> *output)
        : w_(width), in_(input), out_(output) {
        if (!in_ || !out_ || in_->size() < w_ * w_ || out_->size() < w_ * w_) {
            throw std::invalid_argument("");
        }

        plan_ = fftw_plan_r2r_2d(w_, w_, in_->data(), out_->data(), FFTW_REDFT01, FFTW_REDFT01, 0);
    }

    ~Impl() {
        if (plan_) {
            fftw_destroy_plan(plan_);
        }
    }

    void Inverse() {
        for (size_t u = 0; u < w_; ++u) {
            double au = 1;
            double wu = 2;
            if (u == 0) {
                au = 1.0 / std::sqrt(2.0);
                wu = 1;
            }
            for (size_t v = 0; v < w_; ++v) {
                double av = 1;
                double wv = 2;
                if (v == 0) {
                    av = 1.0 / std::sqrt(2.0);
                    wv = 1;
                }

                (*in_)[u * w_ + v] = au * av * (*in_)[u * w_ + v] / (4.0 * wu * wv);
            }
        }

        fftw_execute(plan_);
    }

private:
    size_t w_;
    std::vector<double> *in_;
    std::vector<double> *out_;
    fftw_plan plan_;
};

DctCalculator::DctCalculator(size_t width, std::vector<double> *input, std::vector<double> *output)
    : impl_(std::make_unique<Impl>(width, input, output)) {
}

void DctCalculator::Inverse() {
    impl_->Inverse();
}

DctCalculator::~DctCalculator() = default;
