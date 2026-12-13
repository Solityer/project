CUDA_PATH ?= /usr/local/cuda
LIBTORCH_PATH ?= $(VIRTUAL_ENV)/lib/python3.10/site-packages/torch

NVCC := $(CUDA_PATH)/bin/nvcc

INCLUDES := -I$(CUDA_PATH)/include

LIBS := -L$(CUDA_PATH)/lib64 -lcudart -lcrypto

CUDA_ARCH ?= sm_121
NVCC_FLAGS := -arch=$(CUDA_ARCH)
NVCC_HOST_FLAGS := -Xcompiler=-O2

SRCS := $(wildcard *.cu)
TARGETS := $(SRCS:.cu=)
GAT_TARGET := gat_runner
GAT_SRC := gat_adapter/gat_runner.cu gat_adapter/gat_native_bridge.cu gat_adapter/gat_native_core.cu
GAT_OBJ := $(GAT_SRC:.cu=.o)
GAT_RESOURCE_TARGET := gat_resource_setup
BLST_LIBRARY := third_party/blst/libblst.a
BLST_SOURCES := $(shell find third_party/blst/src third_party/blst/build third_party/blst/bindings -type f)

.PHONY: all baseline-local-build clean

all: $(TARGETS) $(GAT_TARGET) $(GAT_RESOURCE_TARGET)

baseline-local-build: $(GAT_TARGET) $(GAT_RESOURCE_TARGET)

$(BLST_LIBRARY): $(BLST_SOURCES) third_party/blst/build.sh
	cd third_party/blst && ./build.sh

$(GAT_RESOURCE_TARGET): gat_adapter/gat_resource_setup.cu gat_adapter/integer_bound_ledger.hpp gat_adapter/checkpoint_manifest_json.hpp gat_adapter/gat_adapter.hpp $(BLST_LIBRARY)
	$(CXX) -O2 -std=c++17 -x c++ -I. $< -x none $(BLST_LIBRARY) -lcrypto -o $@

%: %.cu
	$(NVCC)  $(NVCC_FLAGS) $(INCLUDES) $(LIBS) $< -o $@

GAT_HDRS := gat_adapter/gat_native_resources.cu gat_adapter/gat_adapter.hpp gat_adapter/gat_witness_numerics.hpp gat_adapter/gat_native_abi.hpp gat_adapter/gat_family_storage.hpp gat_adapter/gat_native_bridge.hpp gat_adapter/gat_native_core.cuh gat_adapter/gat_native_resources.hpp gat_adapter/gat_sparse_route.cuh gat_adapter/output_stream.hpp gat_adapter/checkpoint_manifest_json.hpp gat_adapter/integer_bound_ledger.hpp gat_adapter/lookup_table_index_bits.hpp gat_adapter/signed_round_bounds.hpp gat_adapter/static_table_bounds.hpp gat_adapter/hyrax_gpu_fold.cu gat_adapter/hyrax_gpu_fold_api.hpp cpu-backend.cuh bls12-381.cuh g1-wire.cuh zkrelation-proof.cuh commitment.cuh proof.cuh fr-tensor.cuh g1-tensor.cuh zkmatmul-proof.cuh zkmatmul.cuh zkprod.cuh timer.hpp

$(GAT_OBJ): %.o: %.cu $(GAT_HDRS) $(BLST_LIBRARY)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_HOST_FLAGS) -std=c++17 -DZKDL_USE_BLST_G1_CODEC $(INCLUDES) -I. -Igat_adapter -c $< -o $@

$(GAT_TARGET): $(GAT_OBJ) $(GAT_HDRS) $(BLST_LIBRARY)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_HOST_FLAGS) -std=c++17 -DZKDL_USE_BLST_G1_CODEC $(INCLUDES) $(LIBS) -I. -Igat_adapter $(GAT_OBJ) $(BLST_LIBRARY) -o $@

clean:
	rm -f $(TARGETS) $(GAT_TARGET) $(GAT_RESOURCE_TARGET) $(GAT_OBJ)
