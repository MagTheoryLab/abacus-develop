#ifndef DIAG_CUSOLVER_CUH
#define DIAG_CUSOLVER_CUH

#include <complex>
#include <string>

#include <cusolverDn.h>

/// Dense generalized type-1 eigensolver on one CUDA device.
/// H and S are column-major with an authoritative upper triangle.
class Diag_Cusolver_gvd
{
  public:
    Diag_Cusolver_gvd();
    ~Diag_Cusolver_gvd();

    Diag_Cusolver_gvd(const Diag_Cusolver_gvd &) = delete;
    Diag_Cusolver_gvd &operator=(const Diag_Cusolver_gvd &) = delete;

    static bool use_subset(int n, int nbands);

    // Return false on a recoverable subset failure without updating W or V.
    // retain_vectors keeps the device eigenvectors alive for subsequent GPU DM.
    bool solve_subset(
        int n,
        int nbands,
        const double *h,
        const double *s,
        double *w,
        double *v,
        bool retain_vectors);
    // Solve the full spectrum and return the first nbands eigenpairs.
    void solve_full(
        int n,
        int nbands,
        const double *h,
        const double *s,
        double *w,
        double *v,
        bool retain_vectors);
    void solve_full(
        int n,
        int nbands,
        const std::complex<double> *h,
        const std::complex<double> *s,
        double *w,
        std::complex<double> *v);

    // Construct DM from the last successful real full or subset solve.
    // On failure, report the failing stage; the caller must terminate the solve.
    bool density_from_retained(int bands, const double* weights, double* density, std::string& error);

    // H/S and V are device buffers; W is a host output. H/S are overwritten.
    void Dngvd_device_inplace(int N, double* A, double* B, double* W, double* V, int nvec);
    void Dngvd_device_inplace(int N, std::complex<double>* A, std::complex<double>* B,
                             double* W, std::complex<double>* V, int nvec);

    void Dngvd_double(int N, int M, double *A, double *B, double *W, double *V);
    void Dngvd_complex(int N, int M, std::complex<double> *A, std::complex<double> *B, double *W, std::complex<double> *V);
    void Dngvd_double_device(int N, int M, double* A, double* B, double* W, double* V, int nvec);
    void Dngvd_complex_device(int N,
                              int M,
                              std::complex<double>* A,
                              std::complex<double>* B,
                              double* W,
                              std::complex<double>* V,
                              int nvec);

    void Dngvd(int N, int M, double *A, double *B, double *W, double *V)
    {
        return Dngvd_double(N, M, A, B, W, V);
    };

    void Dngvd(int N, int M, std::complex<double> *A, std::complex<double> *B, double *W, std::complex<double> *V)
    {
        return Dngvd_complex(N, M, A, B, W, V);
    };

    void Dngvd_device(int N, int M, double* A, double* B, double* W, double* V, int nvec)
    {
        return Dngvd_double_device(N, M, A, B, W, V, nvec);
    };

    void Dngvd_device(int N,
                      int M,
                      std::complex<double>* A,
                      std::complex<double>* B,
                      double* W,
                      std::complex<double>* V,
                      int nvec)
    {
        return Dngvd_complex_device(N, M, A, B, W, V, nvec);
    };


  private:
    int m = 0;
    int lda = 0;

    double *d_A = nullptr;
    double *d_B = nullptr;
    double *d_work = nullptr;

    cuDoubleComplex *d_A2 = nullptr;
    cuDoubleComplex *d_B2 = nullptr;
    cuDoubleComplex *d_work2 = nullptr;

    double *d_W = nullptr;
    int *devInfo = nullptr;

    int lwork_double = 0;
    int lwork_complex = 0;
    int info_gpu = 0;

    void prepare_dimension(int N);
    void solve_double(int N, int M, double* A, double* B, double* W);
    void solve_complex(int N, int M, std::complex<double>* A, std::complex<double>* B, double* W);
    void solve_double_inplace(double* A, double* B, double* W);
    void solve_complex_inplace(cuDoubleComplex* A, cuDoubleComplex* B, double* W);

    void finalize();  // for recycling the usage of the static class Diag_Cusolver_gvd

    void release_eigenvectors();
    double* eigenvectors_ = nullptr;
    double* weighted_vectors_ = nullptr;
    double* density_workspace_ = nullptr;
    double* occupations_ = nullptr;
    int rows_ = 0;
    int bands_ = 0;
    cusolverDnHandle_t handle_ = nullptr;
};

#endif
