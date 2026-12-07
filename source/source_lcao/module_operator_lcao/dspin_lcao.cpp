#include "dspin_lcao.h"

#include "source_base/memory_recorder.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"
#include "source_io/module_parameter/parameter.h"
#include "source_lcao/module_deltaspin/mi_tools.h"
#include "source_lcao/module_deltaspin/spin_constrain.h"

#include <algorithm>

#if defined(__CUDA) && defined(__MPI)
#include "source_base/constants.h"
#include "source_lcao/module_deltaspin/lcao_ritz_gpu.h"
#endif

template <typename TK, typename TR>
hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::DeltaSpin(HS_Matrix_K<TK>* hsk_in,
                                                           const std::vector<ModuleBase::Vector3<double>>& kvec_d_in,
                                                           hamilt::HContainer<TR>* hR_in,
                                                           const UnitCell& ucell_in,
                                                           const Grid_Driver* gridD_in,
                                                           const TwoCenterIntegrator* intor,
                                                           const std::vector<double>& orb_cutoff)
    : hamilt::OperatorLCAO<TK, TR>(hsk_in, kvec_d_in, hR_in), intor_(intor), orb_cutoff_(orb_cutoff)
{
    this->cal_type = calculation_type::lcao_sc_lambda;
    this->ucell = &ucell_in;
    this->gridD = gridD_in;
#ifdef __DEBUG
    assert(this->ucell != nullptr);
    assert(this->gridD != nullptr);
#endif
    //set nspin
    this->nspin = PARAM.inp.nspin;
    this->spin_num = this->nspin == 2 ? 2 : 1;

    this->lambda_save.resize(this->ucell->nat * 3, 0.0);
    this->update_lambda_.resize(this->nspin, false);
    this->B_I_data.resize(this->ucell->nat);
    this->B_I_nproj.resize(this->ucell->nat, 0);
}

template <typename TK, typename TR>
hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::~DeltaSpin() = default;

// simple functions to calculate the coefficients from lambda
inline void cal_coeff_lambda(const std::vector<double>& current_lambda, std::vector<double>& coefficients)
{
    coefficients[0] = current_lambda[0];
    coefficients[1] = -current_lambda[0];
}
inline void cal_coeff_lambda(const std::vector<double>& current_lambda, std::vector<std::complex<double>>& coefficients)
{
    const ModuleBase::Vector3<double> lambda(current_lambda[0], current_lambda[1], current_lambda[2]);
    const std::array<std::complex<double>, 4> spinor = spinconstrain::pauli_vector_to_spinor(lambda);
    for (int is = 0; is < 4; ++is)
    {
        coefficients[is] = spinor[is];
    }
}

template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::contributeHR()
{
    // if lambda has not changed, calculate the HR^I = lambda^I\sum_{lm}<phi_mu|alpha^I_{lm}><alpha^I_{lm}|phi_{nu,R}>
    // if lambda has changed, calculate the dHR^I = dlambda^I\sum_{lm}<phi_mu|alpha^I_{lm}><alpha^I_{lm}|phi_{nu,R}> 
    spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();
    // there are three case for contributeHR
    // 1. HR is being rebuilt from scratch (hr_done=false): reset lambda_save and add full lambda
    // 2. HR exists but lambda has changed (hr_done=true, sc_hr_done=false or update_lambda_=true):
    //    compute incremental delta = lambda - lambda_save and add to existing HR
    // 3. HR exists and lambda has not changed: do nothing
    if (!this->needsHRUpdate())
    {
        return;
    }
    if(!this->hr_done)
    {
        // HR is being rebuilt from scratch, so the old DS contribution is gone
        this->lambda_save.assign(this->ucell->nat * 3, 0.0);
    }

    // calculate Hpre^I = \sum_{lm}<phi_mu|alpha^I_{lm}><alpha^I_{lm}|phi_{nu,R}>
    if(!this->initialized)
    {
        const std::vector<ModuleBase::Vector3<int>>& constrain = sc.get_constrain();
        this->cal_constraint_atom_list(constrain);
        this->cal_pre_HR();
        this->initialized = true;
    }
    const std::vector<ModuleBase::Vector3<double>>& lambda = sc.get_sc_lambda();
    
    for(int iat=0;iat<this->ucell->nat;iat++)
    {
        if(!this->constraint_atom_list[iat])
        {
            continue;
        }
        // calculate the delta lambda to update the real space Hamiltonian
        std::vector<double> current_lambda;
        if(this->nspin==4)
        {
            current_lambda = {lambda[iat].x - this->lambda_save[iat*3], 
            lambda[iat].y - this->lambda_save[iat*3+1], 
            lambda[iat].z - this->lambda_save[iat*3+2]};
        }
        else if(this->nspin==2)
        {
            current_lambda = {lambda[iat].z-this->lambda_save[iat*3+2], 0.0, 0.0};
        }
        std::vector<TR> coefficients(this->nspin);

        cal_coeff_lambda(current_lambda, coefficients);

        // magnetic moment = \sum_{\mu\nu,R} dmR * pre_hr
        for(int iap=0;iap<this->pre_hr[iat]->size_atom_pairs();iap++)
        {
            const auto& pair = this->pre_hr[iat]->get_atom_pair(iap);
            const int iat1 = pair.get_atom_i();
            const int iat2 = pair.get_atom_j();
            const int rows = pair.get_row_size();
            const int cols = pair.get_col_size();
            for (int ir = 0; ir < pair.get_R_size(); ++ir)
            {
                const auto& translation = pair.get_R_index(ir);
                const double* projector = pair.get_pointer(ir);
                auto* block = this->hR->find_matrix(iat1, iat2, translation.x, translation.y, translation.z);
                TR* dhr = block->get_pointer();
                if (this->nspin == 2)
                {
                    for (int i = 0; i < pair.get_size(); ++i)
                    {
                        dhr[i] += projector[i] * coefficients[this->current_spin];
                    }
                }
                else
                {
                    const int stride = 2 * cols;
                    for (int row = 0; row < rows; ++row)
                    {
                        for (int col = 0; col < cols; ++col)
                        {
                            const double overlap = projector[row * cols + col];
                            const int index = 2 * row * stride + 2 * col;
                            dhr[index] += overlap * coefficients[0];
                            dhr[index + 1] += overlap * coefficients[1];
                            dhr[index + stride] += overlap * coefficients[2];
                            dhr[index + stride + 1] += overlap * coefficients[3];
                        }
                    }
                }
            }
        }
    }

    // save lambda to lambda_save or update the current_spin in NSPIN=2
    this->update_lambda_[this->current_spin] = false;
    if(this->current_spin == this->spin_num - 1)
    {
        for(int i=0;i<this->ucell->nat;i++)
        {
            if(this->constraint_atom_list[i])
            {
                for(int j=0;j<3;j++)
                {   
                    this->lambda_save[i*3+j] = lambda[i][j];
                }
            }
        }
    }
    this->sc_hr_done = true;
    return;
}

// cal_constraint_atom_list()
template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_constraint_atom_list(const std::vector<ModuleBase::Vector3<int>>& constraints)
{
    this->constraint_atom_list.clear();
    this->constraint_atom_list.resize(this->ucell->nat, false);
#ifdef __DEBUG
    assert(this->ucell->nat == constraints.size());
#endif
    for(int iat=0;iat<this->ucell->nat;iat++)
    {
        if(constraints[iat][0] + constraints[iat][1] + constraints[iat][2] == 0)
        {
            this->constraint_atom_list[iat] = false;
        }
        else
        {
            this->constraint_atom_list[iat] = true;
        }
    }
}

// cal_pre_HR()
template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_pre_HR()
{
    ModuleBase::TITLE("DeltaSpin", "cal_pre_HR");
    if(this->initialized)
    {
        return;
    }
    this->paraV = this->hR->get_paraV();
    ModuleBase::timer::start("DeltaSpin", "cal_pre_HR");
    const int nat = this->ucell->nat;
#if defined(__CUDA) && defined(__MPI)
    this->ritz_projectors_.clear();
#endif
    this->pre_hr.clear();
    this->pre_hr.resize(nat);
    this->B_I_data.clear();
    this->B_I_data.resize(nat);

    // Store one real overlap product per spatial orbital pair.
    const int npol = this->ucell->get_npol();
    std::vector<int> spatial_row_begin(nat + 1, 0);
    std::vector<int> spatial_col_begin(nat + 1, 0);
    for (int iat = 0; iat < nat; ++iat)
    {
        const int rows = this->paraV->get_nrow_atom(iat);
        const int cols = this->paraV->get_ncol_atom(iat);
        assert(rows % npol == 0 && cols % npol == 0);
        spatial_row_begin[iat + 1] = spatial_row_begin[iat] + rows / npol;
        spatial_col_begin[iat + 1] = spatial_col_begin[iat] + cols / npol;
    }
    size_t memory_cost = 0;
    for(int iat=0;iat<this->ucell->nat;iat++)
    {
        if(!this->constraint_atom_list[iat])
        {
            continue;
        }
        
        ModuleBase::Vector3<double> tau0 = ucell->get_tau(iat);
        int T0, I0;
        this->ucell->iat2iait(iat, &I0, &T0);

        // first step: find the adjacent atoms and filter the real adjacent atoms
        AdjacentAtomInfo adjs;
        this->gridD->Find_atom(*ucell, tau0, T0, I0, &adjs);

        std::vector<bool> is_adj(adjs.adj_num + 1, false);
        for (int ad = 0; ad < adjs.adj_num + 1; ++ad)
        {
            const int T1 = adjs.ntype[ad];
            const int I1 = adjs.natom[ad];
            const int iat1 = ucell->itia2iat(T1, I1);
            const ModuleBase::Vector3<int>& R_index1 = adjs.box[ad];
            // choose the real adjacent atoms
            // Note: the distance of atoms should less than the cutoff radius, 
            // When equal, the theoretical value of matrix element is zero, 
            // but the calculated value is not zero due to the numerical error, which would lead to result changes.
            if (this->ucell->cal_dtau(iat, iat1, R_index1).norm() * this->ucell->lat0
                < this->orb_cutoff_[T1] + PARAM.inp.onsite_radius)
            {
                is_adj[ad] = true;
            }
        }
        filter_adjs(is_adj, adjs);

        // second step: prepare the <IJR> pairs for each iat-atom
        this->pre_hr[iat].reset(new hamilt::HContainer<double>(nat));
        for (int ad1 = 0; ad1 < adjs.adj_num + 1; ++ad1)
        {
            const int T1 = adjs.ntype[ad1];
            const int I1 = adjs.natom[ad1];
            const int iat1 = this->ucell->itia2iat(T1, I1);
            const ModuleBase::Vector3<int>& R_index1 = adjs.box[ad1];
            for (int ad2 = 0; ad2 < adjs.adj_num + 1; ++ad2)
            {
                const int T2 = adjs.ntype[ad2];
                const int I2 = adjs.natom[ad2];
                const int iat2 = this->ucell->itia2iat(T2, I2);
                ModuleBase::Vector3<int>& R_index2 = adjs.box[ad2];
                int r_vector[3] = {R_index2.x - R_index1.x, R_index2.y - R_index1.y, R_index2.z - R_index1.z};
                // keep the size of pre_hr for each atom less than this->hR
                if(this->hR->find_matrix(iat1, iat2, r_vector[0], r_vector[1], r_vector[2]) == nullptr)
                {
                    continue;
                }
                hamilt::AtomPair<double> tmp(iat1,
                                             iat2,
                                             r_vector[0],
                                             r_vector[1],
                                             r_vector[2],
                                             spatial_row_begin.data(),
                                             spatial_col_begin.data(),
                                             nat);
                this->pre_hr[iat]->insert_pair(tmp);
            }
        }
        this->pre_hr[iat]->allocate(nullptr, true);

        // third step: calculate the <phi|alpha> overlap integrals
        const int max_l_plus_1 = this->ucell->atoms[T0].nwl + 1;
        std::vector<std::unordered_map<int, std::vector<double>>> nlm_iat0(adjs.adj_num + 1);
        for(int ad = 0; ad < adjs.adj_num + 1; ++ad)
        {
            const int T1 = adjs.ntype[ad];
            const int I1 = adjs.natom[ad];
            const int iat1 = this->ucell->itia2iat(T1, I1);
            const Atom* atom1 = &ucell->atoms[T1];
            const ModuleBase::Vector3<double>& tau1 = adjs.adjacent_tau[ad];

            std::vector<int> all_indexes = paraV->get_indexes_row(iat1);
            std::vector<int> col_indexes = paraV->get_indexes_col(iat1);
            // insert col_indexes into all_indexes to get universal set with no repeat elements
            all_indexes.insert(all_indexes.end(), col_indexes.begin(), col_indexes.end());
            std::sort(all_indexes.begin(), all_indexes.end());
            all_indexes.erase(std::unique(all_indexes.begin(), all_indexes.end()), all_indexes.end());
            for (int iw1l = 0; iw1l < all_indexes.size(); iw1l += npol)
            {
                const int iw1 = all_indexes[iw1l] / npol;
                // only first zeta orbitals in target L of atom iat0 are needed
                std::vector<double> nlm_target(max_l_plus_1 * max_l_plus_1);
                const int L1 = atom1->iw2l[ iw1 ];
                const int N1 = atom1->iw2n[ iw1 ];
                const int m1 = atom1->iw2m[ iw1 ];
                std::vector<std::vector<double>> nlm;
                // nlm is a vector of vectors, but size of outer vector is only 1 here
                // If we are calculating force, we need also to store the gradient
                // and size of outer vector is then 4
                // inner loop : all projectors (L0,M0)

                // convert m (0,1,...2l) to M (-l, -l+1, ..., l-1, l)
                const int M1 = (m1 % 2 == 0) ? -m1 / 2 : (m1 + 1) / 2;
                ModuleBase::Vector3<double> dtau = tau0 - tau1;
                intor_->snap(T1, L1, N1, M1, T0, dtau * this->ucell->lat0, 0 /*cal_deri*/, nlm);

                // select the elements of nlm with target_L (0, 1, 2, 3 ...)
                int target_L = 0, index=0;
                for(int iw =0;iw < this->ucell->atoms[T0].nw; iw++)
                {
                    const int L0 = this->ucell->atoms[T0].iw2l[iw];
                    // only the first zeta of each l-orbital is needed
                    if(L0 == target_L)
                    {
                        for(int m = 0; m < 2*L0+1; m++)
                        {
                            nlm_target[index] = nlm[0][iw+m];
                            index++;
                        }
                        target_L++;
                    }
                }
                nlm_iat0[ad].insert({all_indexes[iw1l], nlm_target});
            }
        }

        // Save B_I overlap data for subspace projection optimization
        this->B_I_data[iat].clear();
        this->B_I_nproj[iat] = max_l_plus_1 * max_l_plus_1;
        for (int ad = 0; ad < adjs.adj_num + 1; ++ad)
        {
            BI_AdjacentData bi_ad;
            bi_ad.iat_adj = this->ucell->itia2iat(adjs.ntype[ad], adjs.natom[ad]);
            bi_ad.R_index = adjs.box[ad];
            bi_ad.nlm = nlm_iat0[ad];
            this->B_I_data[iat].push_back(std::move(bi_ad));
        }

        // fourth step: calculate the <phi|alpha><alpha|phi>
        for (int ad1 = 0; ad1 < adjs.adj_num + 1; ++ad1)
        {
            const int T1 = adjs.ntype[ad1];
            const int I1 = adjs.natom[ad1];
            const int iat1 = ucell->itia2iat(T1, I1);
            ModuleBase::Vector3<int>& R_index1 = adjs.box[ad1];
            const std::unordered_map<int,std::vector<double>>& nlm1 = nlm_iat0[ad1];
            for (int ad2 = 0; ad2 < adjs.adj_num + 1; ++ad2)
            {
                const int T2 = adjs.ntype[ad2];
                const int I2 = adjs.natom[ad2];
                const int iat2 = ucell->itia2iat(T2, I2);
                const std::unordered_map<int,std::vector<double>>& nlm2 = nlm_iat0[ad2];
                ModuleBase::Vector3<int>& R_index2 = adjs.box[ad2];
                ModuleBase::Vector3<int> R_vector(R_index2[0] - R_index1[0],
                                                  R_index2[1] - R_index1[1],
                                                  R_index2[2] - R_index1[2]);
                auto* tmp = this->pre_hr[iat]->find_matrix(iat1, iat2, R_vector[0], R_vector[1], R_vector[2]);
                // if not found , skip this pair of atoms
                if (tmp != nullptr)
                {
                    this->cal_HR_IJR(iat1, iat2, nlm1, nlm2, tmp->get_pointer());
                }
            }
        }
        memory_cost += this->pre_hr[iat]->get_memory_size();
    }
    ModuleBase::Memory::record("DeltaSpin:pre_HR", memory_cost);
    ModuleBase::timer::end("DeltaSpin", "cal_pre_HR");
}

// cal_HR_IJR()
template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_HR_IJR(const int& iat1,
                    const int& iat2,
                    const std::unordered_map<int, std::vector<double>>& nlm1_all,
                    const std::unordered_map<int, std::vector<double>>& nlm2_all,
                    double* data_pointer)
{
    const int npol = this->ucell->get_npol();
    const auto row_indexes = this->paraV->get_indexes_row(iat1);
    const auto col_indexes = this->paraV->get_indexes_col(iat2);
    for (int row = 0; row < row_indexes.size(); row += npol)
    {
        const auto& left = nlm1_all.at(row_indexes[row]);
        for (int col = 0; col < col_indexes.size(); col += npol)
        {
            const auto& right = nlm2_all.at(col_indexes[col]);
            assert(left.size() == right.size());
            double overlap = 0.0;
            for (int projector = 0; projector < left.size(); ++projector)
            {
                overlap += left[projector] * right[projector];
            }
            *data_pointer += overlap;
            ++data_pointer;
        }
    }
}

// cal_moment
template <typename TK, typename TR>
std::vector<double> hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_moment(const HContainer<double>* dmR, const std::vector<ModuleBase::Vector3<int>>& constrain)
{
    const int mag_fold = this->nspin==4?3:1;
    std::vector<double> moment(this->ucell->nat * mag_fold, 0.0);
    if(dmR == nullptr)
    {
        return moment;
    }
    if (!this->initialized)
    {
        //spinconstrain::SpinConstrain<TK>& sc = spinconstrain::SpinConstrain<TK>::getScInstance();
        //auto& constrain = sc.get_constrain();
        this->cal_constraint_atom_list(constrain);
        this->cal_pre_HR();
        this->initialized = true;
    }
    for(int iat=0;iat<this->ucell->nat;iat++)
    {
        if(!this->constraint_atom_list[iat])
        {
            continue;
        }
        // magnetic moment = \sum_{\mu\nu,R} dmR * pre_hr
        for(int iap=0;iap<this->pre_hr[iat]->size_atom_pairs();iap++)
        {
            const auto& tmp = this->pre_hr[iat]->get_atom_pair(iap);
            int iat1 = tmp.get_atom_i();
            int iat2 = tmp.get_atom_j();
            int row_size = tmp.get_row_size();
            int col_size = tmp.get_col_size();
            for(int ir = 0;ir < tmp.get_R_size(); ++ir )
            {
                const ModuleBase::Vector3<int> r_index = tmp.get_R_index(ir);
                double* dmr_data = dmR->find_matrix(iat1, iat2, r_index[0], r_index[1], r_index[2])->get_pointer();
                const double* hr_data = tmp.get_pointer(ir);
                this->cal_moment_IJR(dmr_data, hr_data, row_size, col_size, &moment[iat*mag_fold]);
            }
        }
    }
#ifdef __MPI
    // sum up the magnetic moments
    Parallel_Reduce::reduce_all(moment.data(), moment.size());
#endif 
    return moment;
}

// cal_moment_IJR
template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_moment_IJR(
    const double* dmR, 
    const double* hr,
    const int row_size,
    const int col_size, 
    double* moment
)
{
    // collinear spin case
    double tmp_moment = 0.0;
    for(int i=0;i<row_size*col_size;i++)
    {
        tmp_moment += dmR[i] * hr[i];
    }
    moment[0] += tmp_moment;
}

template<>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>::cal_moment_IJR(
    const double* dmR, 
    const double* hr,
    const int row_size,
    const int col_size, 
    double* moment
)
{
    const int stride = 2 * col_size;
    double tmp_moment[3] = {};
    for (int row = 0; row < row_size; ++row)
    {
        for (int col = 0; col < col_size; ++col)
        {
            const int index = 2 * row * stride + 2 * col;
            const double overlap = hr[row * col_size + col];
            tmp_moment[0] += dmR[index + 1] * overlap;
            tmp_moment[1] += dmR[index + stride] * overlap;
            tmp_moment[2] += dmR[index + stride + 1] * overlap;
        }
    }
    moment[0] += tmp_moment[0];
    moment[1] += tmp_moment[1];
    moment[2] += tmp_moment[2];
}

#if defined(__CUDA) && defined(__MPI)
template <typename TK, typename TR>
const std::vector<std::vector<std::complex<double>>>& hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::ritz_projectors(
    const std::vector<ModuleBase::Vector3<double>>& kpoints,
    const std::vector<int>& local_owners,
    int spatial,
    int projectors)
{
    int rebuild = this->ritz_projectors_.empty() || this->ritz_kpoints_ != kpoints
                  || this->ritz_owners_ != local_owners || this->ritz_spatial_ != spatial
                  || this->ritz_projector_count_ != projectors;
    // All ranks must enter the same folding collectives when any owner changes.
    Parallel_Reduce::reduce_max(rebuild);
    if (rebuild)
    {
        this->ritz_projectors_.clear();
        this->ritz_projectors_.resize(kpoints.size());
        for (std::size_t ik = 0; ik < kpoints.size(); ++ik)
        {
            auto folded = this->fold_ritz_projectors(kpoints[ik], spatial, projectors);
            if (local_owners[ik])
            {
                this->ritz_projectors_[ik] = std::move(folded);
            }
        }
        this->ritz_kpoints_ = kpoints;
        this->ritz_owners_ = local_owners;
        this->ritz_spatial_ = spatial;
        this->ritz_projector_count_ = projectors;
    }
    return this->ritz_projectors_;
}

template <typename TK, typename TR>
std::vector<std::complex<double>> hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::fold_ritz_projectors(
    const ModuleBase::Vector3<double>& k, int spatial, int projectors) const
{
    const int size = spatial * projectors;
    std::vector<std::complex<double>> folded(size);
    int offset = 0;
    const int* orbital_start = this->ucell->get_iat2iwt();
    for (int atom = 0; atom < this->ucell->nat; ++atom)
    {
        for (const auto& neighbor : this->B_I_data[atom])
        {
            const auto& r = neighbor.R_index;
            const double angle = ModuleBase::TWO_PI * (k.x * r.x + k.y * r.y + k.z * r.z);
            const std::complex<double> phase(std::cos(angle), std::sin(angle));
            for (const auto& orbital : neighbor.nlm)
            {
                const int iw = orbital_start[neighbor.iat_adj] + orbital.first;
                // The row/column intersection contributes each overlap once.
                if (this->paraV->para_2d().irloc(iw) >= 0 && this->paraV->para_2d().icloc(iw) >= 0)
                {
                    const int first = iw / 2 * projectors + offset;
                    for (int ip = 0; ip < orbital.second.size(); ++ip)
                    {
                        folded[first + ip] += phase * orbital.second[ip];
                    }
                }
            }
        }
        offset += this->B_I_nproj[atom];
    }
    Parallel_Reduce::reduce_all(folded.data(), size);
    return folded;
}

template <typename TK, typename TR>
spinconstrain::RitzProjectorGeometry hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::ritz_geometry() const
{
    spinconstrain::RitzProjectorGeometry geometry;
    geometry.projector_counts = this->B_I_nproj;
    const int* orbital_start = this->ucell->get_iat2iwt();
    std::vector<int> orbitals(this->ucell->nat);
    for (int atom = 0; atom < orbitals.size(); ++atom)
    {
        const int it = this->ucell->iat2it[atom];
        orbitals[atom] = this->ucell->atoms[it].nw;
    }

    // B(k)^* B(k) includes pairs outside the real-space H(R) cutoff.
    // Preserve the original pre_hr definition by subtracting those pairs.
    std::vector<int> kept;
    for (int atom = 0; atom < this->ucell->nat; ++atom)
    {
        const auto& neighbors = this->B_I_data[atom];
        const int projectors = this->B_I_nproj[atom];
        std::vector<int> offsets;
        offsets.reserve(neighbors.size());
        for (const auto& near : neighbors)
        {
            const int begin = geometry.factors.size();
            offsets.push_back(begin);
            geometry.factors.resize(begin + orbitals[near.iat_adj] * projectors, 0.0);
            for (const auto& orbital : near.nlm)
            {
                const int iw = orbital_start[near.iat_adj] + orbital.first;
                if (this->paraV->para_2d().irloc(iw) >= 0 && this->paraV->para_2d().icloc(iw) >= 0)
                {
                    const int offset = begin + orbital.first / 2 * projectors;
                    std::copy(orbital.second.begin(), orbital.second.end(), geometry.factors.begin() + offset);
                }
            }
        }
        for (int i = 0; i < neighbors.size(); ++i)
        {
            const auto& left = neighbors[i];
            const int row = orbital_start[left.iat_adj] / 2;
            for (int j = 0; j < neighbors.size(); ++j)
            {
                const auto& right = neighbors[j];
                const int col = orbital_start[right.iat_adj] / 2;
                const auto r = right.R_index - left.R_index;
                kept.push_back(this->pre_hr[atom]->find_matrix(left.iat_adj, right.iat_adj, r) != nullptr);
                geometry.omitted.push_back({atom, row, col, orbitals[left.iat_adj], orbitals[right.iat_adj],
                                            projectors, offsets[i], offsets[j], r});
            }
        }
    }
    const int pair_count = kept.size();
    if (pair_count == 0)
    {
        return geometry;
    }
    Parallel_Reduce::reduce_all(kept.data(), pair_count);
    int omitted = 0;
    for (int i = 0; i < pair_count; ++i)
    {
        if (kept[i] == 0)
        {
            geometry.omitted[omitted++] = geometry.omitted[i];
        }
    }
    geometry.omitted.resize(omitted);
    if (omitted == 0)
    {
        geometry.factors.clear();
    }
    else
    {
        const int count = geometry.factors.size();
        Parallel_Reduce::reduce_all(geometry.factors.data(), count);
    }
    return geometry;
}
#endif

// cal_PI_sub: compute P_I_sub(k) = D_I(k)^dag D_I(k) for all constrained atoms
// D_I(k) = B_I(k) * C_k, where B_I(k)[lm, mu] = sum_R <alpha_I_lm|phi_{mu,R}> exp(ik·R)
// C_k is the 2D-block distributed wavefunction matrix
template <typename TK, typename TR>
void hamilt::DeltaSpin<hamilt::OperatorLCAO<TK, TR>>::cal_PI_sub(
    const ModuleBase::Vector3<double>& kvec_d,
    const std::complex<double>* psi_k,
    const int nbands_global,
    std::vector<std::vector<std::complex<double>>>& PI_sub) const
{
    const int nat = this->ucell->nat;
    PI_sub.resize(nat);

    const int nrow_local = this->paraV->para_2d().nrloc();   // local rows of C_k
    const int ncol_local = this->paraV->ncol_bands;        // local band columns of C_k
    const int lda = nrow_local;  // leading dimension (column-major for ScaLAPACK)

    for (int iat = 0; iat < nat; iat++)
    {
        if (!this->constraint_atom_list[iat])
        {
            PI_sub[iat].clear();
            continue;
        }

        const int r = this->B_I_nproj[iat];
        // D_I_local: r × nbands_global, initialized to zero
        // We accumulate local contributions, then MPI_Allreduce
        std::vector<std::complex<double>> D_I(r * nbands_global, {0.0, 0.0});

        for (const BI_AdjacentData& bi_ad : this->B_I_data[iat])
        {
            // Phase factor: exp(i * 2pi * k · R)
            const double arg = 2.0 * M_PI * (kvec_d.x * bi_ad.R_index.x
                                            + kvec_d.y * bi_ad.R_index.y
                                            + kvec_d.z * bi_ad.R_index.z);
            const std::complex<double> phase(cos(arg), sin(arg));

            for (const std::pair<const int, std::vector<double>>& nlm_pair : bi_ad.nlm)
            {
                const int iw_global = nlm_pair.first;
                const std::vector<double>& nlm_vec = nlm_pair.second;
                // Check if this global orbital index is in our local rows
                const int iw_local = this->paraV->para_2d().irloc(iw_global);
                if (iw_local < 0) { continue;
                }

                // D_I[lm + jb_global * r] += nlm_vec[lm] * phase * C_k[iw_local, jb_local]
                // Column-major storage for BLAS: D_I[lm + jb * r]
                // C_k is column-major: C_k[irow, icol] = psi_k[irow + icol * lda]
                for (int jb_local = 0; jb_local < ncol_local; jb_local++)
                {
                    const int jb_global = this->paraV->para_2d().icglb(jb_local);
                    const std::complex<double> c_val = phase * psi_k[iw_local + jb_local * lda];
                    for (int lm = 0; lm < r; lm++)
                    {
                        D_I[lm + jb_global * r] += nlm_vec[lm] * c_val;
                    }
                }
            }
        }

        // MPI_Allreduce to sum D_I across all processes
#ifdef __MPI
        MPI_Allreduce(MPI_IN_PLACE, D_I.data(), 2 * r * nbands_global,
                      MPI_DOUBLE, MPI_SUM, this->paraV->para_2d().comm());
#endif

        // Compute P_I_sub = D_I^dag D_I (nbands × nbands Hermitian matrix)
        // Using zgemm: C = alpha * A^H * B + beta * C
        // A = D_I (r × nbands), B = D_I (r × nbands)
        // C = P_I_sub (nbands × nbands)
        PI_sub[iat].resize(nbands_global * nbands_global, {0.0, 0.0});
        const std::complex<double> one = {1.0, 0.0};
        const std::complex<double> zero_c = {0.0, 0.0};
        // D_I is stored column-major: D_I[lm + jb_global * r]
        // zgemm: P = D^H * D, where D is r × nbands (column-major)
        // A^H: conjugate transpose of A (nbands × r)
        // B: D_I (r × nbands)
        // Result: nbands × nbands
        zgemm_("C", "N", &nbands_global, &nbands_global, &r,
               &one, D_I.data(), &r,
               D_I.data(), &r,
               &zero_c, PI_sub[iat].data(), &nbands_global);
    }
}

template class hamilt::DeltaSpin<hamilt::OperatorLCAO<double, double>>;
template class hamilt::DeltaSpin<hamilt::OperatorLCAO<std::complex<double>, double>>;
template class hamilt::DeltaSpin<hamilt::OperatorLCAO<std::complex<double>, std::complex<double>>>;
