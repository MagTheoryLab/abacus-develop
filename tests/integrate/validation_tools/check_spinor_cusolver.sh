#!/usr/bin/env bash
set -eo pipefail

tools=$(cd "$(dirname "$0")" && pwd)
source "$tools/props_common.sh"
source "$tools/props_mat.sh"
tests=$(cd "$tools/../.." && pwd)
exe=$(command -v "${1:-abacus}")
read -r -a mpi_flags <<< "${ABACUS_MPIEXEC_PREFLAGS:-}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ln -s "$tests/PP_ORB" "$work/PP_ORB"
export OMP_NUM_THREADS=1

for spin in nsoc soc; do
    fixture="$tests/tests_basic_nao_multik/scf_nspin4_${spin}_hr"
    for mode in cpu-scalapack_gvx cpu-cusolver gpu-cusolver cpu-cusolver-noexport gpu-cusolver-noexport; do
        dir="$work/$spin/$mode"
        echo "O2 $spin $mode"
        mkdir -p "$dir"
        cp "$fixture"/{KPT,STRU} "$dir/"
        sed -E '/^[[:space:]]*(device|ks_solver)[[:space:]]/d' "$fixture/INPUT" > "$dir/INPUT"
        solver=${mode#*-}
        if [[ "$mode" = *-noexport ]]; then
            sed -i.bak '/^out_hsr[[:space:]]/d' "$dir/INPUT"
        fi
        printf '\ndevice %s\nks_solver %s\n' "${mode%%-*}" "${solver%-noexport}" >> "$dir/INPUT"
        (cd "$dir" && "${ABACUS_MPIEXEC:-mpirun}" "${ABACUS_MPIEXEC_NUMPROC_FLAG:--np}" 2 "${mpi_flags[@]}" "$exe" > stdout.log)
        out="$dir/OUT.autotest"
        grep -q '#SCF IS CONVERGED#' "$out/running_scf.log"
        grep '!FINAL_ETOT_IS' "$out/running_scf.log" > "$dir/energy"
        if [[ "$mode" = cpu-scalapack_gvx ]]; then
            oracle="$dir"
        else
            if [[ "$mode" != *-noexport ]]; then
                compare_hr_csr "$oracle/OUT.autotest/hrs1_nao.csr" "$out/hrs1_nao.csr"
                python3 "$COMPARE_SCRIPT" "$oracle/OUT.autotest/sr_nao.csr" "$out/sr_nao.csr" 8
            fi
            python3 "$COMPARE_SCRIPT" "$oracle/energy" "$dir/energy" 7
        fi
    done
done
