#include "source_hsolver/diago_dav_subspace.h"
#include "source_base/parallel_global.h"
#include "source_base/parallel_reduce.h"
#include "source_base/parallel_comm.h"
#include "source_base/kernels/math_kernel_op.h"
#include <memory>

#ifdef ABACUS_DAV_GPU_TEST
#include <ATen/kernels/blas.h>
#endif

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

namespace
{
template <typename Device, typename HAction, typename SAction>
class TestHSOperator : public hsolver::HSOperator<std::complex<double>, Device>
{
  public:
    TestHSOperator(const HAction& h, const SAction& s) : h_(h), s_(s) {}
    void update_k(const int) override {}
    void hpsi(const std::complex<double>* x, std::complex<double>* hx,
              const int ld, const int count) const override
    {
        h_(x, hx, ld, count);
    }
    void spsi(const std::complex<double>* x, std::complex<double>* sx,
              const int ld, const int count) const override
    {
        s_(x, sx, ld, count);
    }
  private:
    const HAction& h_;
    const SAction& s_;
};

template <typename Device>
void check_nearly_dependent_corrections(const bool generalized,
                                       const bool distributed,
                                       const bool identity_overlap,
                                       const bool exercise_restarts)
{
    using Complex = std::complex<double>;
    int ranks = 1;
    int rank = 0;
#ifdef __MPI
    std::unique_ptr<MPICommGroup> group;
    if (distributed)
    {
        group.reset(new MPICommGroup(POOL_WORLD));
        ranks = group->gsize;
        rank = group->grank;
    }
#endif
    const int dim = 16;
    const int bands = 3;
    const int stride = dim + 3;
    std::vector<double> metric(dim, 1.0);
    if (generalized)
    {
        for (int i = 0; i < dim; ++i)
        {
            metric[i] = 1.0 + 0.125 * (i * ranks + rank);
        }
    }
    std::vector<Complex> psi(bands * stride, Complex(0.0));
    // All three approximate eigenvectors have the same small contaminating
    // direction. Independently normalized corrections are almost dependent.
    for (int band = 0; band < bands; ++band)
    {
        // Interleave global components across ranks so the Gram matrix needs
        // contributions from every rank, not just the eigensolver root.
        if (band % ranks == rank)
        {
            const int local = band / ranks;
            psi[band * stride + local] = 1.0 / std::sqrt(metric[local]);
        }
        if (7 % ranks == rank)
        {
            psi[band * stride + 7 / ranks] = Complex(1e-7 * (band + 1), -2e-7);
        }
        if (exercise_restarts)
        {
            for (int i = 0; i < dim; ++i)
            {
                const double phase = (band + 1) * (i * ranks + rank + 1);
                psi[band * stride + i] += Complex(0.1 * std::sin(phase), 0.1 * std::cos(phase));
            }
        }
        std::fill(psi.begin() + band * stride + dim,
                  psi.begin() + (band + 1) * stride, Complex(123.0, -45.0));
    }
    int hamiltonian_applications = 0;
    const auto h = [&metric, &hamiltonian_applications, ranks, rank](const Complex* in, Complex* out, const int ld, const int count)
    {
        ++hamiltonian_applications;
        std::vector<Complex> input(ld * count);
        std::vector<Complex> output(ld * count);
        base_device::memory::synchronize_memory_op<Complex, base_device::DEVICE_CPU, Device>()(
            input.data(), in, ld * count);
        for (int band = 0; band < count; ++band)
        {
            for (int i = 0; i < ld; ++i)
            {
                output[band * ld + i] = (i * ranks + rank + 1) * metric[i] * input[band * ld + i];
            }
        }
        base_device::memory::synchronize_memory_op<Complex, Device, base_device::DEVICE_CPU>()(
            out, output.data(), ld * count);
    };
    int overlap_applications = 0;
    const auto s = [&metric, &overlap_applications](const Complex* in, Complex* out, const int ld, const int count)
    {
        ++overlap_applications;
        std::vector<Complex> input(ld * count);
        std::vector<Complex> output(ld * count);
        base_device::memory::synchronize_memory_op<Complex, base_device::DEVICE_CPU, Device>()(
            input.data(), in, ld * count);
        for (int band = 0; band < count; ++band)
        {
            for (int i = 0; i < ld; ++i)
            {
                output[band * ld + i] = metric[i] * input[band * ld + i];
            }
        }
        base_device::memory::synchronize_memory_op<Complex, Device, base_device::DEVICE_CPU>()(
            out, output.data(), ld * count);
    };
    std::vector<double> precondition(dim, 1.0);
    std::vector<double> eigenvalues(bands, 0.0);
    const double threshold = exercise_restarts ? 1e-14 : 1e-12;
    const int max_iterations = exercise_restarts ? 200 : 50;
    const std::vector<double> thresholds(bands, threshold);
#ifdef __MPI
    const hsolver::diag_comm_info comm = {distributed ? POOL_WORLD : MPI_COMM_SELF, rank, ranks};
#else
    const hsolver::diag_comm_info comm = {0, 1};
#endif
    hsolver::Diago_DavSubspace<Complex, Device> solver(precondition, bands, dim, 2,
                                              threshold, max_iterations, comm, 0, 0, identity_overlap);
    container::Tensor device_psi(container::DataTypeToEnum<Complex>::value,
                                 container::DeviceTypeToEnum<Device>::value, {bands * stride});
    base_device::memory::synchronize_memory_op<Complex, Device, base_device::DEVICE_CPU>()(
        device_psi.data<Complex>(), psi.data(), bands * stride);
    TestHSOperator<Device, decltype(h), decltype(s)> op(h, s);
    solver.diag(op, device_psi.data<Complex>(), stride, eigenvalues.data(), thresholds, false);
    if (identity_overlap)
    {
        EXPECT_EQ(overlap_applications, 0);
    }
    else
    {
        EXPECT_GT(overlap_applications, 0);
    }
    if (exercise_restarts)
    {
        // Three residual columns fill the six-column workspace immediately.
        // Further H applications require restarting from the Ritz vectors.
        EXPECT_GT(hamiltonian_applications, 3);
    }
    base_device::memory::synchronize_memory_op<Complex, base_device::DEVICE_CPU, Device>()(
        psi.data(), device_psi.data<Complex>(), bands * stride);
    for (int band = 0; band < bands; ++band)
    {
        EXPECT_NEAR(eigenvalues[band], band + 1.0, 1e-10);
        double residual = 0.0;
        for (int i = 0; i < dim; ++i)
        {
            residual += std::norm(((i * ranks + rank + 1) - eigenvalues[band])
                                  * metric[i] * psi[band * stride + i]);
        }
        if (distributed)
        {
            Parallel_Reduce::reduce_pool(residual);
        }
        const double residual_tolerance = exercise_restarts ? 1e-7 : 1e-9;
        EXPECT_LT(std::sqrt(residual), residual_tolerance);
        for (int other = 0; other < bands; ++other)
        {
            Complex overlap = 0.0;
            for (int i = 0; i < dim; ++i)
            {
                overlap += std::conj(psi[band * stride + i]) * metric[i]
                           * psi[other * stride + i];
            }
            if (distributed)
            {
                Parallel_Reduce::reduce_pool(overlap);
            }
            EXPECT_NEAR(std::abs(overlap - Complex(band == other ? 1.0 : 0.0)), 0.0, 1e-10);
        }
    }
}
}

TEST(DiagoDavSubspace, NearlyDependentCorrections)
{
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(false, false, false, false);
}

TEST(DiagoDavSubspace, IdentityOverlapNearlyDependentCorrections)
{
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(false, false, true, false);
}

TEST(DiagoDavSubspace, IdentityOverlapRestarts)
{
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(false, false, false, true);
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(false, false, true, true);
}

TEST(DiagoDavSubspace, GeneralizedOverlapAndPaddedWavefunctions)
{
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(true, false, false, false);
}

#ifdef __CUDA
TEST(DiagoDavSubspace, GpuNearlyDependentCorrections)
{
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(false, false, false, false);
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(false, false, true, false);
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(true, false, false, false);
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(false, false, true, true);
}
#ifdef __MPI
TEST(DiagoDavSubspace, DistributedCorrections)
{
    MPICommGroup group(POOL_WORLD);
    if (group.gsize < 2)
    {
        GTEST_SKIP() << "Requires at least two ranks";
    }
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(true, true, false, false);
    check_nearly_dependent_corrections<base_device::DEVICE_CPU>(false, true, true, false);
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(true, true, false, false);
    check_nearly_dependent_corrections<base_device::DEVICE_GPU>(false, true, true, false);
}
#endif
#endif

#if defined(ABACUS_DAV_GPU_TEST) && defined(__CUDA)
namespace hsolver
{
// Direct driver for Diago_DavSubspace::diag_zhegvx, used only by the
// single-precision GPU fallback tests below: uploads a crafted subspace state
// into the solver's device buffers, runs the subspace eigensolve entry, and
// downloads the Ritz coefficients. Friended by Diago_DavSubspace; production
// callers go through diag().
class DavSubspaceFallbackTestAccess
{
  public:
    template <typename T, typename Device>
    static void diag_zhegvx(Diago_DavSubspace<T, Device>& solver,
                            const int nbase,
                            const int nband,
                            const std::vector<T>& psi,
                            const std::vector<T>& hpsi,
                            const std::vector<T>& spsi,
                            const std::vector<T>& hcc,
                            const std::vector<T>& scc,
                            std::vector<typename GetTypeReal<T>::type>& eigenvalues,
                            std::vector<T>& vcc)
    {
        using Real = typename GetTypeReal<T>::type;
        const int nbx = solver.nbase_x;
        using upload_op = base_device::memory::synchronize_memory_op<T, Device, base_device::DEVICE_CPU>;
        using download_op = base_device::memory::synchronize_memory_op<T, base_device::DEVICE_CPU, Device>;
        upload_op()(solver.psi_in_iter, psi.data(), psi.size());
        upload_op()(solver.hpsi, hpsi.data(), hpsi.size());
        upload_op()(solver.spsi, spsi.data(), spsi.size());
        upload_op()(solver.hcc, hcc.data(), hcc.size());
        upload_op()(solver.scc, scc.data(), scc.size());
        std::vector<Real> eig(nbx, Real(0));
        solver.diag_zhegvx(nbase, nband, solver.hcc, solver.scc, nbx, &eig, solver.vcc);
        eigenvalues = eig;
        vcc.resize(static_cast<size_t>(nbase) * nbx);
        download_op()(vcc.data(), solver.vcc, vcc.size());
    }
};
} // namespace hsolver
#endif

namespace
{
int test_rank = 0;
int test_nproc = 1;
#ifdef ABACUS_DAV_GPU_TEST
using TestDevice = base_device::DEVICE_GPU;
#else
using TestDevice = base_device::DEVICE_CPU;
#endif

template <typename T>
class DiagonalOperator : public hsolver::HSOperator<T, TestDevice>
{
  public:
    using Real = typename GetTypeReal<T>::type;
    explicit DiagonalOperator(const Real overlap) : overlap_(overlap) {}

    void update_k(const int) override {}

    void hpsi(const T* x, T* hx, const int ld, const int nvec) const override
    {
        std::vector<T> values(ld * nvec);
        base_device::memory::synchronize_memory_op<T, base_device::DEVICE_CPU, TestDevice>()(
            values.data(), x, values.size());
        for (int band = 0; band < nvec; ++band)
        {
            for (int i = 0; i < ld; ++i)
            {
                values[band * ld + i] *= overlap(i + test_rank * ld) * eigenvalue(i + test_rank * ld);
            }
        }
        base_device::memory::synchronize_memory_op<T, TestDevice, base_device::DEVICE_CPU>()(
            hx, values.data(), values.size());
    }

    void spsi(const T* x, T* sx, const int ld, const int nvec) const override
    {
        std::vector<T> values(ld * nvec);
        base_device::memory::synchronize_memory_op<T, base_device::DEVICE_CPU, TestDevice>()(
            values.data(), x, values.size());
        for (int i = 0; i < ld * nvec; ++i)
        {
            values[i] *= overlap(i % ld + test_rank * ld);
        }
        base_device::memory::synchronize_memory_op<T, TestDevice, base_device::DEVICE_CPU>()(
            sx, values.data(), values.size());
    }

    Real overlap(const int i) const { return overlap_ == Real(1) ? Real(1) : overlap_ * (Real(1) + Real(0.1) * i); }

    static Real eigenvalue(const int i) { return Real(i - 3); }

  private:
    Real overlap_;
};

template <typename T>
void solve_and_check(const int nbands,
                     const int dim,
                     const int ld,
                     std::vector<T>& psi,
                     const typename GetTypeReal<T>::type overlap,
                     const typename GetTypeReal<T>::type precondition_value,
                     const double tolerance,
                     const double check_tolerance)
{
    using Real = typename GetTypeReal<T>::type;
    std::vector<Real> precondition(dim, precondition_value);
    std::vector<Real> eigenvalues(nbands, 0);
    const std::vector<double> thresholds(nbands, tolerance);
#ifdef __MPI
    const hsolver::diag_comm_info comm(POOL_WORLD, test_rank, test_nproc);
#else
    const hsolver::diag_comm_info comm(test_rank, test_nproc);
#endif
    DiagonalOperator<T> op(overlap);
    hsolver::Diago_DavSubspace<T, TestDevice> solver(precondition, nbands, dim, 2, tolerance, 30, comm, 0, 0, false);
    T* device_psi = nullptr;
    base_device::memory::resize_memory_op<T, TestDevice>()(device_psi, psi.size());
    base_device::memory::synchronize_memory_op<T, TestDevice, base_device::DEVICE_CPU>()(
        device_psi, psi.data(), psi.size());
    solver.diag(op, device_psi, ld, eigenvalues.data(), thresholds, false, 6);
    base_device::memory::synchronize_memory_op<T, base_device::DEVICE_CPU, TestDevice>()(
        psi.data(), device_psi, psi.size());
    for (int band = 0; band < nbands; ++band)
    {
        EXPECT_NEAR(eigenvalues[band], DiagonalOperator<T>::eigenvalue(band), check_tolerance);
        double norm = 0;
        double residual = 0;
        for (int i = 0; i < dim; ++i)
        {
            EXPECT_TRUE(std::isfinite(std::abs(psi[band * ld + i])));
            const double weight = std::norm(std::complex<double>(psi[band * ld + i]));
            norm += op.overlap(i + test_rank * dim) * weight;
            const double delta = op.overlap(i + test_rank * dim) * (DiagonalOperator<T>::eigenvalue(i + test_rank * dim) - eigenvalues[band]);
            residual += delta * delta * weight;
        }
        Parallel_Reduce::reduce_pool(norm);
        Parallel_Reduce::reduce_pool(residual);
        EXPECT_NEAR(norm, 1.0, check_tolerance);
        EXPECT_LE(std::sqrt(residual), check_tolerance);
        for (int i = dim; i < ld; ++i)
        {
            EXPECT_EQ(psi[band * ld + i], T(0));
        }
    }
    // A second solve must accept the returned eigenvectors without a zero-direction breakdown.
    // Exercise the context-free overload used by LR and Python callers too.
    solver.diag(op, device_psi, ld, eigenvalues.data(), thresholds, false);
    base_device::memory::delete_memory_op<T, TestDevice>()(device_psi);
    for (int band = 0; band < nbands; ++band)
    {
        EXPECT_NEAR(eigenvalues[band], DiagonalOperator<T>::eigenvalue(band), check_tolerance);
    }
}

template <typename T>
class DavSubspaceTest : public testing::Test {};
#if defined(__LCAO) && !defined(ABACUS_DAV_GPU_TEST)
using DavTypes = testing::Types<std::complex<double>, std::complex<float>, double>;
#else
using DavTypes = testing::Types<std::complex<double>, std::complex<float>>;
#endif
TYPED_TEST_SUITE(DavSubspaceTest, DavTypes);

TYPED_TEST(DavSubspaceTest, ExactInitialRitzPairs)
{
    if (test_nproc > 1 && !std::is_same<TypeParam, std::complex<double>>::value) { GTEST_SKIP(); }
    const int dim = 10;
    const int ld = 12;
    std::vector<TypeParam> psi(2 * ld, 0);
    if (test_rank == 0)
    {
        // Rotated basis: retaining the initial Ritz coefficients is essential on early return.
        psi[0] = 0.6;
        psi[1] = 0.8;
        psi[ld] = -0.8;
        psi[ld + 1] = 0.6;
    }
    solve_and_check(2, dim, ld, psi, 1, 1, 1e-6, 2e-5);
}

TYPED_TEST(DavSubspaceTest, MixedConvergedBandsAndOverlap)
{
    if (test_nproc > 1 && !std::is_same<TypeParam, std::complex<double>>::value) { GTEST_SKIP(); }
    const int dim = 10;
    const int psi_size = 3 * dim;
    // Scaling H and S together preserves eigenvalues and the condition number of S.
    // Exact-band residuals must not become duplicate correction directions.
    const double overlap_scales[] = {4, 5, 8};
    for (const double overlap : overlap_scales)
    {
        SCOPED_TRACE(overlap);
        std::vector<TypeParam> psi(psi_size, 0);
        if (test_rank == 0)
        {
            psi[0] = 0.5;
            psi[dim + 1] = 0.4;
            psi[dim + 3] = 0.3;
            psi[2 * dim + 2] = 0.5;
        }
        solve_and_check(3, dim, dim, psi, overlap, 1, 1e-6, 2e-5);
    }
}

TEST(DavSubspace, TinyPositiveResidual)
{
    const int dim = 6;
    std::vector<std::complex<double>> psi(dim, 0);
    if (test_rank == 0)
    {
        psi[0] = 1;
        psi[1] = 1e-14;
    }
    solve_and_check(1, dim, dim, psi, 1, 1, 1e-12, 1e-12);
}

TEST(DavSubspace, TinyResidualAboveRequestedToleranceStillExpands)
{
    const int dim = 6;
    std::vector<std::complex<double>> psi(dim, 0);
    if (test_rank == 0)
    {
        psi[0] = 1;
        psi[1] = 1e-13;
    }
    // The tiny-residual safeguard must not become a floor on the requested tolerance.
    solve_and_check(1, dim, dim, psi, 1, 1, 1e-14, 1e-14);
}

TEST(DavSubspace, SmallPreconditionedDirectionIsNotConvergence)
{
    const int dim = 6;
    std::vector<std::complex<double>> psi(dim, 0);
    if (test_rank == 0)
    {
        psi[0] = 0.6;
        psi[1] = 0.8;
    }
    solve_and_check(1, dim, dim, psi, 1, 1e14, 1e-12, 1e-11);
}

TEST(DavSubspace, LooseEnergyToleranceStillExpandsOrdinaryResidual)
{
    const int dim = 6;
    std::vector<std::complex<double>> psi(dim, 0);
    if (test_rank == 0)
    {
        psi[0] = std::sqrt(1.0 - 0.02 * 0.02);
        psi[1] = 0.02;
    }
    // Smooth band energy tolerances can be loose. Preserve the ordinary first
    // expansion instead of treating a non-negligible residual as a zero direction.
    solve_and_check(1, dim, dim, psi, 1, 1, 0.1, 1e-11);
}

TEST(DavSubspace, RepeatedSubspaceRefresh)
{
    const int dim = 10;
    std::vector<std::complex<double>> psi(dim, 0);
    if (test_rank == 0)
    {
        psi[0] = std::sqrt(0.5);
        psi[1] = std::complex<double>(0, 0.5);
        psi[2] = 0.5;
    }
    // One band and two workspace vectors require refresh to remove both excited components.
    solve_and_check(1, dim, dim, psi, 1, 1, 1e-14, 1e-6);
}

TEST(DavSubspace, NoncontiguousActiveBandsWithSpinorComponents)
{
    const int dim = 12;
    std::vector<std::complex<double>> psi(4 * dim, 0);
    if (test_rank == 0)
    {
        psi[0] = 1;
        psi[dim + 1] = std::sqrt(0.91);
        psi[dim + 6] = std::complex<double>(0, 0.3);
        psi[2 * dim + 2] = 1;
        psi[3 * dim + 3] = std::sqrt(0.91);
        psi[3 * dim + 7] = std::complex<double>(0.18, 0.24);
    }
    // Active bands 1 and 3 have weight in both halves of spinor-shaped storage.
    solve_and_check(4, dim, dim, psi, 1, 1, 1e-12, 1e-11);
}

#if defined(ABACUS_DAV_GPU_TEST) && defined(__CUDA)
// The single-precision GPU fallback rebuilds the subspace matrices in double
// precision and drops directions that are linearly dependent at float32
// resolution. Craft such a state directly: basis column nbase-1 duplicates
// column dup except for a perturbation below float32 resolution, so the
// overlap handed to the single-precision solver is exactly singular while the
// double-precision rebuild still resolves (and truncates) the degenerate
// direction. If the fallback did not run, the singular overlap would throw
// out of diag_zhegvx and fail this test.
TEST(DavSubspaceFallbackGpu, RecoversFromSubResolutionDuplicateDirection)
{
    if (test_nproc > 1) { GTEST_SKIP(); }
    using T = std::complex<float>;
    const int dim = 64;
    const int nbase = 6;
    const int nband = 3;
    const int david_ndim = 6;
    const int dup = 0;
    const int extra = 5;
    const float eps = 1e-8f; // perturbation below the float32 resolution of 1

    // basis columns 0..nbase-2 are coordinate vectors; column nbase-1 is
    // e_dup + eps * e_extra
    std::vector<T> psi(static_cast<size_t>(nbase) * dim, T(0));
    std::vector<T> hpsi(static_cast<size_t>(nbase) * dim, T(0));
    for (int j = 0; j + 1 < nbase; ++j)
    {
        psi[j * dim + j] = T(1);
        hpsi[j * dim + j] = T(0.25f * j); // diagonal H with h_d = 0.25 * d
    }
    psi[(nbase - 1) * dim + dup] = T(1);
    psi[(nbase - 1) * dim + extra] = T(eps);
    hpsi[(nbase - 1) * dim + extra] = T(0.25f * extra * eps); // h_dup = 0
    const std::vector<T> spsi = psi;                          // S = I

    const int nbx = nband * david_ndim;
    std::vector<T> hcc(static_cast<size_t>(nbase) * nbx, T(0));
    std::vector<T> scc(static_cast<size_t>(nbase) * nbx, T(0));
    for (int i = 0; i < nbase; ++i)
    {
        for (int j = 0; j < nbase; ++j)
        {
            std::complex<double> hij = 0;
            std::complex<double> sij = 0;
            for (int d = 0; d < dim; ++d)
            {
                const std::complex<double> pi = psi[i * dim + d];
                hij += std::conj(pi) * std::complex<double>(hpsi[j * dim + d]);
                sij += std::conj(pi) * std::complex<double>(spsi[j * dim + d]);
            }
            hcc[i + j * nbx] = T(hij);
            scc[i + j * nbx] = T(sij); // rounds the duplicate block to exactly singular
        }
    }

    std::vector<typename GetTypeReal<T>::type> precondition(dim, 1.0f);
#ifdef __MPI
    const hsolver::diag_comm_info comm(POOL_WORLD, test_rank, test_nproc);
#else
    const hsolver::diag_comm_info comm(test_rank, test_nproc);
#endif
    hsolver::Diago_DavSubspace<T, TestDevice> solver(precondition, nband, dim, david_ndim, 1e-6, 30, comm, 0, 0, false);

    std::vector<typename GetTypeReal<T>::type> eigenvalues;
    std::vector<T> vcc;
    hsolver::DavSubspaceFallbackTestAccess::diag_zhegvx(solver, nbase, nband, psi, hpsi, spsi, hcc, scc,
                                                        eigenvalues, vcc);

    // lowest eigenvalues of the diagonal H restricted to the retained span
    const double expected[3] = {0.0, 0.25, 0.5};
    for (int b = 0; b < nband; ++b)
    {
        EXPECT_NEAR(eigenvalues[b], expected[b], 1e-5);
    }

    // reconstruct the Ritz vectors and check residuals and orthonormality
    // (S = I) at single-precision level: the fallback casts its results back
    // to float32
    std::vector<std::complex<double>> ritz(static_cast<size_t>(nband) * dim, 0);
    for (int b = 0; b < nband; ++b)
    {
        for (int j = 0; j < nbase; ++j)
        {
            const std::complex<double> c = vcc[j + b * nbx];
            for (int d = 0; d < dim; ++d)
            {
                ritz[b * dim + d] += c * std::complex<double>(psi[j * dim + d]);
            }
        }
    }
    for (int a = 0; a < nband; ++a)
    {
        double norm = 0;
        double residual = 0;
        for (int d = 0; d < dim; ++d)
        {
            norm += std::norm(ritz[a * dim + d]);
            const std::complex<double> r = (0.25 * d - eigenvalues[a]) * ritz[a * dim + d];
            residual += std::norm(r);
        }
        EXPECT_NEAR(norm, 1.0, 1e-4);
        EXPECT_LE(std::sqrt(residual), 1e-4);
        for (int b = a + 1; b < nband; ++b)
        {
            std::complex<double> cross = 0;
            for (int d = 0; d < dim; ++d)
            {
                cross += std::conj(ritz[a * dim + d]) * ritz[b * dim + d];
            }
            EXPECT_NEAR(std::abs(cross), 0.0, 1e-4);
        }
    }
}
#endif

#ifndef ABACUS_DAV_GPU_TEST
void check_breakdown(const double precondition)
{
    const int dim = 10;
    std::vector<std::complex<double>> psi(2 * dim, 0);
    psi[0] = 1;
    psi[dim + 1] = 0.8;
    psi[dim + 3] = 0.6;
    std::cout.rdbuf(std::cerr.rdbuf());
    solve_and_check(2, dim, dim, psi, 1, precondition, 1e-12, 1e-11);
}

TEST(DavSubspaceDeathTest, ZeroDirectionWithNonzeroResidual)
{
    if (test_nproc > 1) { GTEST_SKIP(); }
    EXPECT_EXIT(check_breakdown(std::numeric_limits<double>::infinity()),
                testing::ExitedWithCode(1),
                "unusable preconditioned direction; band=2, k-point=7.*residual_norm=.*residual_threshold=.*direction_norm=0");
}

TEST(DavSubspaceDeathTest, NonfiniteDirection)
{
    if (test_nproc > 1) { GTEST_SKIP(); }
    EXPECT_EXIT(check_breakdown(std::numeric_limits<double>::quiet_NaN()),
                testing::ExitedWithCode(1),
                "unusable preconditioned direction; band=2, k-point=7.*residual_norm=.*direction_norm=nan");
}

void construct_with_too_small_basis()
{
    const int dim = 19;
    std::vector<double> precondition(dim, 1.0);
#ifdef __MPI
    const hsolver::diag_comm_info comm(POOL_WORLD, test_rank, test_nproc);
#else
    const hsolver::diag_comm_info comm(test_rank, test_nproc);
#endif
    std::cout.rdbuf(std::cerr.rdbuf());
    hsolver::Diago_DavSubspace<std::complex<double>, TestDevice> solver(precondition, 10, dim, 4, 1e-12, 30, comm, 0, 0, false);
}

TEST(DavSubspaceDeathTest, SubspaceExceedsBasisSize)
{
    if (test_nproc > 1) { GTEST_SKIP(); }
    EXPECT_EXIT(construct_with_too_small_basis(),
                testing::ExitedWithCode(1),
                "dav_subspace requires pw_diag_ndim x nbands = 40 plane-wave basis functions, but only 19 are available");
}
#endif
} // namespace

int main(int argc, char** argv)
{
    int nthread = 1;
    Parallel_Global::read_pal_param(argc, argv, test_nproc, nthread, test_rank);
#ifdef __MPI
    POOL_WORLD = MPI_COMM_WORLD;
    KP_WORLD = MPI_COMM_NULL;
    INT_BGROUP = MPI_COMM_NULL;
    BP_WORLD = MPI_COMM_NULL;
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
#endif
#ifdef ABACUS_DAV_GPU_TEST
    ModuleBase::createGpuBlasHandle();
    ct::kernels::createGpuBlasHandle();
    ct::kernels::createGpuSolverHandle();
#endif
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
#ifdef ABACUS_DAV_GPU_TEST
    ct::kernels::destroyGpuSolverHandle();
    ct::kernels::destroyGpuBlasHandle();
    ModuleBase::destoryBLAShandle();
#endif
#ifdef __MPI
    Parallel_Global::finalize_mpi();
#endif
    return result;
}
