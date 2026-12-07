AddTest(
  TARGET MODULE_LCAO_density_gather_test
  LIBS parameter psi base device
  KEEP_FEATURE_DEFINITIONS __MPI
  SOURCES test_density_gather.cpp ../density_gather.cpp ../transfer.cpp ../func_transfer.cpp
    ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp
    ../../../source_basis/module_ao/parallel_orbitals.cpp
)
if(USE_CUDA AND ENABLE_MPI)
AddTest(
  TARGET MODULE_LCAO_folding_hr_gpu_test
  LIBS parameter psi base device CUDA::cudart
  KEEP_FEATURE_DEFINITIONS __CUDA __MPI
  SOURCES test_folding_hr_gpu.cpp ../folding_hr_gpu.cu ../func_folding.cpp
    ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp
    ../../../source_basis/module_ao/parallel_orbitals.cpp
)
AddTest(
  TARGET MODULE_LCAO_spinor_hr_gpu_test
  LIBS parameter psi base device CUDA::cudart
  KEEP_FEATURE_DEFINITIONS __CUDA __MPI
  SOURCES test_spinor_hr_gpu.cpp ../../module_gint/kernel/spinor_hr_gpu.cu
    ../folding_hr_gpu.cu ../func_folding.cpp
    ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp
    ../../../source_basis/module_ao/parallel_orbitals.cpp
)
endif()
if(ENABLE_LCAO)
  addtest(
    TARGET MODULE_LCAO_hcontainer_test
    LIBS parameter psi base device
    SOURCES test_hcontainer.cpp ../base_matrix.cpp ../hcontainer.cpp
            ../atom_pair.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

  addtest(
    TARGET MODULE_LCAO_hcontainer_complex_test
    LIBS parameter psi base device
    SOURCES test_hcontainer_complex.cpp ../base_matrix.cpp ../hcontainer.cpp
            ../atom_pair.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

  # This driver only measures time and memory; keep it with the opt-in benchmarks.
  if(ENABLE_GOOGLEBENCH)
    addtest(
      TARGET MODULE_LCAO_hcontainer_cost_test
      LIBS parameter psi base device
      SOURCES test_hcontainer_time.cpp ../base_matrix.cpp ../hcontainer.cpp
              ../atom_pair.cpp
              ../../../source_basis/module_ao/parallel_orbitals.cpp)
  endif()

  addtest(
    TARGET MODULE_LCAO_hcontainer_folding_test
    LIBS parameter psi base device
    SOURCES test_func_folding.cpp ../base_matrix.cpp ../hcontainer.cpp
            ../atom_pair.cpp ../func_folding.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

  addtest(
    TARGET MODULE_LCAO_hcontainer_transfer_test
    LIBS parameter psi base device
    SOURCES test_transfer.cpp
            ../func_transfer.cpp
            ../base_matrix.cpp
            ../hcontainer.cpp
            ../atom_pair.cpp
            ../transfer.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

  abacus_copy_test_files(parallel_hcontainer_tests.sh)
  find_program(BASH bash)
  add_test(
    NAME MODULE_LCAO_hcontainer_para_test
    COMMAND ${BASH} parallel_hcontainer_tests.sh
            "$<TARGET_FILE:MODULE_LCAO_hcontainer_transfer_test>"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

  addtest(
    TARGET MODULE_LCAO_hcontainer_output_test
    LIBS parameter base device
    SOURCES test_hcontainer_output.cpp ../output_hcontainer.cpp
            ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

  if(ENABLE_MPI)
    add_test(
      NAME MODULE_LCAO_hcontainer_output_test_parallel
      COMMAND
        ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:MODULE_LCAO_hcontainer_output_test> ${MPIEXEC_POSTFLAGS}
        --gtest_filter=OutputHContainerFlattenedTest.NonidentityBlockCyclicMaps)
    set_tests_properties(
      MODULE_LCAO_hcontainer_output_test_parallel
      PROPERTIES PROCESSORS 4 TIMEOUT 45 ENVIRONMENT "OMP_NUM_THREADS=1")
  endif()

  abacus_copy_test_files(support)

  addtest(
    TARGET MODULE_LCAO_hcontainer_add_value_test
    LIBS parameter ${math_libs} psi base device
    SOURCES test_add_value.cpp ../base_matrix.cpp ../hcontainer.cpp
            ../atom_pair.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp)

endif()
