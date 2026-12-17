# cushr_gpu/Makefile
#
# Builds the Week-4 K=1 GPU Viterbi binary and the Week-5 kernel unit tests.
#
# Toolchain assumptions (the lab A100 box):
#   - CUDA Toolkit 12.x (nvcc on PATH)
#   - A100 => compute capability 8.0 => -arch=sm_80
#   - g++ for the host C++ that nvcc dispatches to
#
# We REUSE the CPU library sources (Lattice loader, scorers, decoder, cnpy) so
# the GPU run loads the .npz and scores edges with the exact same code as the
# oracle. nvcc compiles those .cpp files as host code automatically.

NVCC      ?= nvcc
ARCH      ?= sm_80
# -O2 host opt, C++17 to match cushr_cpu, and the include dirs for the CPU lib.
NVCCFLAGS  = -std=c++17 -O2 -arch=$(ARCH) \
             -I. -I../cushr_cpu/include -I../cushr_cpu/vendor \
             -DGIT_COMMIT=\"$(GIT_COMMIT)\"
# Stamped into every benchmark CSV row (results/ provenance). "-dirty" marks a
# build from uncommitted sources.
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD -- . 2>/dev/null || echo -dirty)
# Rewritten only when GIT_COMMIT changes, so the benchmark binaries (which
# depend on it) are rebuilt exactly when their stamped commit would be stale.
COMMIT_STAMP := .commit_stamp
$(shell echo '$(GIT_COMMIT)' | cmp -s - $(COMMIT_STAMP) || echo '$(GIT_COMMIT)' > $(COMMIT_STAMP))
LDLIBS     = -lz   # cnpy needs zlib

# CPU library sources we link against (host-compiled by nvcc).
CPU_DIR  = ../cushr_cpu
CPU_SRC  = $(CPU_DIR)/src/lattice.cpp $(CPU_DIR)/src/scorer.cpp \
           $(CPU_DIR)/src/decoder.cpp $(CPU_DIR)/src/metrics.cpp \
           $(CPU_DIR)/vendor/cnpy.cpp

# Device + host driver sources for the main binary.
GPU_SRC  = viterbi_k1.cu host_driver.cu

# Device + test sources for the unit-test binary.
TEST_SRC = viterbi_k1.cu tests/test_viterbi_k1.cu

.PHONY: all test test-kbest test-score bench clean

all: cushr_viterbi_k1

# Main binary: K=1 GPU decode + bit-identical comparison to CPU.
cushr_viterbi_k1: $(GPU_SRC) $(CPU_SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $(GPU_SRC) $(CPU_SRC) $(LDLIBS)

# Week-5 unit tests (synthetic in-memory lattices, edge cases).
cushr_viterbi_tests: $(TEST_SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $(TEST_SRC) $(LDLIBS)

# Run BOTH the K=1 (viterbi) and K-best unit suites.
test: cushr_viterbi_tests cushr_kbest_tests cushr_score_tests
	./cushr_viterbi_tests
	./cushr_kbest_tests
	./cushr_score_tests

# ---- Week-6 K-best (K2) --------------------------------------------------
# K-best decode driver: runs the warp-level k-best merge over every sentence
# and checks score-equivalence against the Week-3 CPU TopKDecoder.
KBEST_SRC = kbest_merge_warp.cu host_driver_kbest.cu
cushr_kbest: $(KBEST_SRC) $(CPU_SRC) bench_common.cuh $(COMMIT_STAMP)
	$(NVCC) $(NVCCFLAGS) -o $@ $(KBEST_SRC) $(CPU_SRC) $(LDLIBS)

# K-best unit tests (synthetic lattices, no CPU lib / npz needed).
KBEST_TEST_SRC = kbest_merge_warp.cu tests/test_kbest_merge.cu
cushr_kbest_tests: $(KBEST_TEST_SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $(KBEST_TEST_SRC) $(LDLIBS)

test-kbest: cushr_kbest_tests
	./cushr_kbest_tests

# ---- Week-8 batched (K3 sweep + K5 paths) --------------------------------
# Batched decode driver: one global topo sweep over memory-bounded sentence
# chunks (--batch N), with top-K path reconstruction and CPU score-equivalence.
BATCHED_SRC = kbest_merge_warp.cu score_edges.cu host_driver_batched.cu
cushr_batched: $(BATCHED_SRC) $(CPU_SRC) bench_common.cuh $(COMMIT_STAMP)
	$(NVCC) $(NVCCFLAGS) -o $@ $(BATCHED_SRC) $(CPU_SRC) $(LDLIBS)

# Same binary with the cap-64 merge (K=48/64) unrolled 32x, for the unroll
# before/after comparison (results/, item 8). Not the shipped kernel.
cushr_batched_unroll64: $(BATCHED_SRC) $(CPU_SRC) bench_common.cuh $(COMMIT_STAMP)
	$(NVCC) $(NVCCFLAGS) -DCUSHR_UNROLL64=32 -o $@ $(BATCHED_SRC) $(CPU_SRC) $(LDLIBS)

# ---- Week-10 K4 (CP-5): learned scoring on the device -------------------
# score_edges.cu is linked into cushr_batched above; --scorer biaffine --k4
# twopass|fused picks the device path. The unit tests need neither the CPU
# library nor an .npz.
SCORE_TEST_SRC = score_edges.cu tests/test_score_edges.cu
cushr_score_tests: $(SCORE_TEST_SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SCORE_TEST_SRC) $(LDLIBS)

test-score: cushr_score_tests
	./cushr_score_tests

# ---- Week-7 benchmarking (CP-4) ------------------------------------------
# The actual runs happen on the cluster via slurm (nvcc/ncu are not local):
#   sbatch bench_kbest.slurm      # full-dataset timing+recall -> kbest_bench.csv
#   sbatch profile_kbest.slurm    # Nsight Compute            -> ncu_kbest_K*.csv
# Then, anywhere with Python:
#   python make_benchmark_md.py   # -> KBEST_BENCHMARK.md + plots
bench: cushr_kbest
	@echo "Built cushr_kbest. Now submit the benchmark jobs:"
	@echo "  sbatch bench_kbest.slurm"
	@echo "  sbatch profile_kbest.slurm"
	@echo "then: python make_benchmark_md.py"

clean:
	rm -f cushr_viterbi_k1 cushr_viterbi_tests cushr_kbest cushr_kbest_tests cushr_batched cushr_batched_unroll64 cushr_score_tests
