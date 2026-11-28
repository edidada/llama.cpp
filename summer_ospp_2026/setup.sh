#!/usr/bin/env bash
# Unpack the zip, build, then run the K3 tests on A100.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
revision=a8575a3ef4e2631d0540b2879fff86ad8411dbf6
archive="$root/llama.cpp-$revision.zip"
source_dir="$root/llama.cpp-$revision"
build_dir=${LLAMA_BUILD_DIR:-"$root/build"}
jobs=${LLAMA_BUILD_JOBS:-6}
bin="$build_dir/bin"

[[ $jobs =~ ^[1-9][0-9]*$ ]]
if [[ ! -d $source_dir ]]; then
    unzip -q "$archive" -d "$root"
fi

# K3: RVV on, SpacemiT backend on.
if [[ -e /proc/set_ai_thread ]]; then
    cmake_args=(
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_C_COMPILER=/usr/bin/gcc
        -DCMAKE_CXX_COMPILER=/usr/bin/g++
        -DCMAKE_C_FLAGS='-g -fno-omit-frame-pointer -mtune=spacemit-a100'
        -DCMAKE_CXX_FLAGS='-g -fno-omit-frame-pointer -mtune=spacemit-a100'
        -DBUILD_SHARED_LIBS=ON
        -DGGML_RVV=ON
        -DGGML_RV_ZFH=ON
        -DGGML_RV_ZVFH=ON
        -DGGML_RV_ZBA=ON
        -DGGML_RV_ZICBOP=ON
        -DGGML_RV_ZIHINTPAUSE=ON
        -DGGML_RV_ZVFBFWMA=OFF
        -DGGML_CPU_RISCV64_SPACEMIT=ON
        -DGGML_CPU_REPACK=OFF
        -DGGML_LLAMAFILE=ON
        -DGGML_OPENMP=OFF
        -DGGML_NATIVE=OFF
        -DGGML_LTO=OFF
        -DGGML_BLAS=OFF
        -DLLAMA_OPENSSL=OFF
        -DLLAMA_BUILD_TESTS=ON
        -DLLAMA_BUILD_TOOLS=ON
    )
else
    cmake_args=(
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_NATIVE=ON
        -DLLAMA_BUILD_TESTS=ON
        -DLLAMA_OPENSSL=OFF
    )
fi
if [[ -n ${CMAKE_TOOLCHAIN_FILE:-} ]]; then
    cmake_args+=("-DCMAKE_TOOLCHAIN_FILE=$CMAKE_TOOLCHAIN_FILE")
fi

cmake -S "$source_dir" -B "$build_dir" "${cmake_args[@]}"
cmake --build "$build_dir" --parallel "$jobs"

printf 'Source: %s\nBuild:  %s\n' "$source_dir" "$build_dir"

# Q4_1: download Qwen2.5-1.5B-Instruct fp16 GGUF, then llama-quantize fp16.gguf q4_1.gguf Q4_1
# MXFP4 has no llama-quantize type. Use a GGUF that already contains MXFP4 weights.
mxfp4=${MXFP4_MODEL:-<mxfp4.gguf>}
q4_1=${Q4_1_MODEL:-<q4_1.gguf>}

# Run on A100, CPU 8-15.
k3_a100() {
    SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15 \
    LD_LIBRARY_PATH="$bin" \
    bash --noprofile --norc -c 'echo $$ > /proc/set_ai_thread && exec taskset -c 8-15 "$@"' k3 "$@"
}

if [[ -e /proc/set_ai_thread ]]; then
    k3_a100 "$bin/test-backend-ops" test -b CPU -o GATED_DELTA_NET
    k3_a100 "$bin/test-backend-ops" perf -b CPU -o GATED_DELTA_NET
    if [[ -f $mxfp4 ]]; then
        k3_a100 "$bin/llama-bench" -v -m "$mxfp4" --repack 1 -ngl 0 -t 8 -p 1 -n 0 -r 1
        k3_a100 "$bin/llama-bench" -m "$mxfp4" --repack 1 -ngl 0 -t 8 -p 128 -n 128 -b 512 -ub 128 -fa off -r 5
    fi
    if [[ -f $q4_1 ]]; then
        k3_a100 "$bin/llama-bench" -v -m "$q4_1" --repack 1 -ngl 0 -t 8 -p 1 -n 0 -r 1
        k3_a100 "$bin/llama-bench" -m "$q4_1" --repack 1 -ngl 0 -t 8 -p 128 -n 128 -b 512 -ub 128 -fa off -r 5 -o json
    fi
fi
