#include "folding_hr_gpu.h"
#include "hcontainer.h"
#include "source_base/libm/libm.h"
#include "source_base/module_device/device_check.h"
#include "source_base/timer.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace hamilt
{
namespace
{
int index_size(size_t n)
{
    if (n > INT_MAX) throw std::overflow_error("GPU H(R) folding index exceeds INT_MAX");
    return static_cast<int>(n);
}

template <typename T>
struct Buffer
{
    T* device = nullptr;
    explicit Buffer(size_t n)
    {
        const size_t bytes = std::max<size_t>(1, n) * sizeof(T);
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&device), bytes));
    }
    ~Buffer()
    {
        CHECK_CUDA(cudaFree(device));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Pair
{
    int rows;
    int cols;
    int row;
    int col;
    int nr;
    int values;
    int phases;
};

__global__ void fold_pairs(const Pair* pairs,
                           const int2* tiles,
                           const double2* values,
                           const double2* first,
                           const double2* second,
                           const double2* phases,
                           double2* out,
                           int ld)
{
    const int2 tile = tiles[blockIdx.x];
    const Pair p = pairs[tile.x];
    const int i = tile.y + threadIdx.x;
    if (i >= p.rows * p.cols) return;
    double re = 0.0;
    double im = 0.0;
    for (int ir = 0; ir < p.nr; ++ir)
    {
        double2 v = values[p.values + ir * p.rows * p.cols + i];
        if (first != nullptr)
        {
            const double2 a = first[p.values + ir * p.rows * p.cols + i];
            v.x = __dadd_rn(v.x, a.x);
            v.y = __dadd_rn(v.y, a.y);
        }
        if (second != nullptr)
        {
            const double2 a = second[p.values + ir * p.rows * p.cols + i];
            v.x = __dadd_rn(v.x, a.x);
            v.y = __dadd_rn(v.y, a.y);
        }
        const double2 z = phases[p.phases + ir];
        // Preserve the CPU complex multiply/add order, without contraction.
        re = __dadd_rn(re, __dsub_rn(__dmul_rn(z.x, v.x), __dmul_rn(z.y, v.y)));
        im = __dadd_rn(im, __dadd_rn(__dmul_rn(z.x, v.y), __dmul_rn(z.y, v.x)));
    }
    out[(p.col + i % p.cols) * ld + p.row + i / p.cols] = make_double2(re, im);
}
}

struct FoldingHrGpu::Impl
{
    int rows;
    int cols;
    int nk;
    int ntiles;
    size_t nvalues;
    std::vector<Pair> pairs;
    std::vector<ModuleBase::Vector3<int>> lattice;
    std::unique_ptr<Buffer<Pair>> device_pairs;
    std::unique_ptr<Buffer<int2>> tiles;
    std::unique_ptr<Buffer<double2>> values;
    std::unique_ptr<Buffer<double2>> phases;
    std::unique_ptr<Buffer<double2>> output;
};

FoldingHrGpu::FoldingHrGpu(const HContainer<std::complex<double>>& hr,
                         const std::vector<ModuleBase::Vector3<double>>& kpoints)
    : impl_(new Impl)
{
    ModuleBase::timer::start("FoldingHrGpu", "layout");
    auto& p = *impl_;
    p.rows = hr.get_paraV()->para_2d().nrloc();
    p.cols = hr.get_paraV()->para_2d().ncloc();
    index_size(size_t(p.rows) * p.cols);
    p.nk = index_size(kpoints.size());
    p.nvalues = 0;
    std::vector<int2> tiles;
    for (int ip = 0; ip < hr.size_atom_pairs(); ++ip)
    {
        const auto& ap = hr.get_atom_pair(ip);
        const Pair pair = {ap.get_row_size(), ap.get_col_size(), ap.get_begin_row(), ap.get_begin_col(),
                           index_size(ap.get_R_size()), index_size(p.nvalues), index_size(p.lattice.size())};
        if (pair.row < 0 || pair.col < 0 || pair.rows < 0 || pair.cols < 0
            || pair.row + pair.rows > p.rows || pair.col + pair.cols > p.cols)
        {
            throw std::invalid_argument("GPU folding invalid local atom-pair layout");
        }
        const int count = index_size(size_t(pair.rows) * pair.cols);
        p.pairs.push_back(pair);
        for (int ir = 0; ir < pair.nr; ++ir) p.lattice.push_back(ap.get_R_index(ir));
        p.nvalues += size_t(count) * pair.nr;
        index_size(p.nvalues);
        for (size_t i = 0; i < size_t(count); i += 256) tiles.push_back(make_int2(ip, index_size(i)));
    }
    p.ntiles = index_size(tiles.size());
    p.device_pairs.reset(new Buffer<Pair>(p.pairs.size()));
    p.tiles.reset(new Buffer<int2>(tiles.size()));
    p.values.reset(new Buffer<double2>(p.nvalues));
    const size_t phase_count = p.lattice.size() * p.nk;
    p.phases.reset(new Buffer<double2>(phase_count));
    const size_t output_size = size_t(p.rows) * p.cols;
    p.output.reset(new Buffer<double2>(output_size));
    if (!p.pairs.empty())
        CHECK_CUDA(cudaMemcpy(p.device_pairs->device, p.pairs.data(), p.pairs.size() * sizeof(Pair), cudaMemcpyHostToDevice));
    if (!tiles.empty())
        CHECK_CUDA(cudaMemcpy(p.tiles->device, tiles.data(), tiles.size() * sizeof(int2), cudaMemcpyHostToDevice));
    std::vector<double2> phases(p.lattice.size() * p.nk);
    for (int ik = 0; ik < p.nk; ++ik)
    {
        for (size_t ir = 0; ir < p.lattice.size(); ++ir)
        {
            const auto r = p.lattice[ir];
            const ModuleBase::Vector3<double> dr(r.x, r.y, r.z);
            const double angle = (kpoints[ik] * dr) * ModuleBase::TWO_PI;
            double s = 0.0;
            double c = 0.0;
            ModuleBase::libm::sincos(angle, &s, &c);
            phases[ik * p.lattice.size() + ir] = make_double2(c, s);
        }
    }
    if (!phases.empty())
        CHECK_CUDA(cudaMemcpy(p.phases->device, phases.data(), phases.size() * sizeof(double2), cudaMemcpyHostToDevice));
    ModuleBase::timer::end("FoldingHrGpu", "layout");
}

FoldingHrGpu::~FoldingHrGpu() = default;

void FoldingHrGpu::upload(const HContainer<std::complex<double>>& hr)
{
    ModuleBase::timer::start("FoldingHrGpu", "upload");
    auto& p = *impl_;
    if (hr.size_atom_pairs() != p.pairs.size()
        || hr.get_paraV()->para_2d().nrloc() != p.rows || hr.get_paraV()->para_2d().ncloc() != p.cols)
        throw std::invalid_argument("GPU folding layout changed");
    const auto* wrapper = hr.get_wrapper();
    const auto wrapper_address = reinterpret_cast<std::uintptr_t>(wrapper);
    bool contiguous = wrapper != nullptr;
    for (int ip = 0; ip < hr.size_atom_pairs(); ++ip)
    {
        const auto& ap = hr.get_atom_pair(ip);
        const auto& pair = p.pairs[ip];
        if (ap.get_row_size() != pair.rows || ap.get_col_size() != pair.cols
            || ap.get_begin_row() != pair.row || ap.get_begin_col() != pair.col || ap.get_R_size() != pair.nr)
            throw std::invalid_argument("GPU folding atom-pair layout changed");
        const size_t count = size_t(pair.rows) * pair.cols;
        for (int ir = 0; ir < pair.nr; ++ir)
        {
            const auto r = ap.get_R_index(ir);
            const auto expected = p.lattice[pair.phases + ir];
            if (r.x != expected.x || r.y != expected.y || r.z != expected.z)
                throw std::invalid_argument("GPU folding lattice order changed");
            if (count)
            {
                const size_t offset = pair.values + ir * count;
                const auto block_address = reinterpret_cast<std::uintptr_t>(ap.get_pointer(ir));
                contiguous = contiguous && block_address == wrapper_address + offset * sizeof(double2);
            }
        }
    }
    std::vector<double2> staging;
    const void* source = wrapper;
    if (p.nvalues && !contiguous)
    {
        staging.resize(p.nvalues);
        for (int ip = 0; ip < hr.size_atom_pairs(); ++ip)
        {
            const auto& ap = hr.get_atom_pair(ip);
            const auto& pair = p.pairs[ip];
            const size_t count = size_t(pair.rows) * pair.cols;
            if (count == 0)
            {
                continue;
            }
            for (int ir = 0; ir < pair.nr; ++ir)
            {
                auto* dest = staging.data() + pair.values + ir * count;
                const auto* block = ap.get_pointer(ir);
                const size_t bytes = count * sizeof(double2);
                std::memcpy(dest, block, bytes);
            }
        }
        source = staging.data();
    }
    if (p.nvalues)
    {
        const size_t bytes = p.nvalues * sizeof(double2);
        CHECK_CUDA(cudaMemcpy(p.values->device, source, bytes, cudaMemcpyHostToDevice));
    }
    ModuleBase::timer::end("FoldingHrGpu", "upload");
}

std::complex<double>* FoldingHrGpu::fold(int ik)
{
    return fold_device(ik,
                       reinterpret_cast<const std::complex<double>*>(impl_->values->device),
                       impl_->nvalues);
}

std::complex<double>* FoldingHrGpu::fold_device(int ik,
                                                const std::complex<double>* values,
                                                size_t count)
{
    return fold_impl(ik, values, nullptr, nullptr, count);
}

std::complex<double>* FoldingHrGpu::fold_with_device_addend(
    int ik,
    const std::complex<double>* addend,
    size_t count)
{
    if (count && addend == nullptr) throw std::invalid_argument("GPU folding device addend is null");
    return fold_impl(ik,
                     reinterpret_cast<const std::complex<double>*>(impl_->values->device),
                     addend,
                     nullptr,
                     count);
}

std::complex<double>* FoldingHrGpu::fold_with_device_addends(
    int ik,
    const std::complex<double>* first,
    const std::complex<double>* second,
    size_t count)
{
    if (count && (first == nullptr || second == nullptr))
    {
        throw std::invalid_argument("GPU folding device addend is null");
    }
    return fold_impl(ik,
                     reinterpret_cast<const std::complex<double>*>(impl_->values->device),
                     first,
                     second,
                     count);
}

std::complex<double>* FoldingHrGpu::fold_impl(int ik,
                                              const std::complex<double>* values,
                                              const std::complex<double>* first,
                                              const std::complex<double>* second,
                                              size_t count)
{
    auto& p = *impl_;
    if (ik < 0 || ik >= p.nk) throw std::out_of_range("GPU folding k index");
    if (count != p.nvalues) throw std::invalid_argument("GPU folding value count changed");
    if (count && values == nullptr) throw std::invalid_argument("GPU folding device values are null");
    ModuleBase::timer::start("FoldingHrGpu", "fold");
    CHECK_CUDA(cudaMemset(p.output->device, 0, size_t(p.rows) * p.cols * sizeof(double2)));
    if (p.ntiles)
    {
        fold_pairs<<<p.ntiles, 256>>>(p.device_pairs->device,
                                    p.tiles->device,
                                    reinterpret_cast<const double2*>(values),
                                    reinterpret_cast<const double2*>(first),
                                    reinterpret_cast<const double2*>(second),
                                    p.phases->device + ik * p.lattice.size(), p.output->device, p.rows);
        CHECK_CUDA(cudaGetLastError());
    }
    ModuleBase::timer::end("FoldingHrGpu", "fold");
    return reinterpret_cast<std::complex<double>*>(p.output->device);
}
}
