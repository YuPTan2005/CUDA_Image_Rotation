/**
 * @file npp_arch_helper.cuh
 * @brief CUDA device selection, architecture lookup, and CUDA/NPP status checks.
 *
 * The architecture tables, device ranking, and CUDA error-checking helpers
 * were adapted from NVIDIA CUDA Samples, Common/helper_cuda.h.
 * https://github.com/NVIDIA/cuda-samples/blob/master/Common/helper_cuda.h
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * See THIRD_PARTY_NOTICES.txt for the upstream license and disclaimer.
 *
 * @author Tan Yu Ping (local implementation and modifications)
 * @date 2026-12-14
 * @version 1.0
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <npp.h>

/**
 * @brief Look up the symbolic name of a CUDA Runtime status.
 * @param error CUDA Runtime status code.
 * @return A string managed by the CUDA Runtime.
 */
inline const char *_cudaGetErrorEnum(cudaError_t error)
{
    return cudaGetErrorName(error);
}

/// Exception type used after a CUDA or NPP status check reports a failure.
struct GpuCheckFailure {};

/**
 * @brief Report an unsuccessful CUDA Runtime call.
 * @tparam T CUDA Runtime status type, normally cudaError_t.
 * @param result Status returned by the call.
 * @param func Source text of the checked expression.
 * @param file Source filename of the checked expression.
 * @param line Source line of the checked expression.
 * @throws GpuCheckFailure If the status is nonzero.
 */
template <typename T>
inline void check(T result, char const *const func, const char *const file,
           int const line)
{
    if (result)
    {
        fprintf(stderr, "CUDA error at %s:%d code=%u(%s) \"%s\" \n", file, line,
                static_cast<unsigned int>(result), _cudaGetErrorEnum(result), func);
        throw GpuCheckFailure{};
    }
}

/**
 * @brief Report an NPP status other than NPP_SUCCESS, including warnings.
 * @param status Status returned by the NPP call.
 * @param expression Source text of the checked expression.
 * @param file Source filename of the checked expression.
 * @param line Source line of the checked expression.
 * @throws GpuCheckFailure If the status differs from NPP_SUCCESS.
 */
inline void check(NppStatus status, const char* expression,
                  const char* file, int line)
{
    if (status != NPP_SUCCESS) {
        fprintf(stderr, "NPP status %d at %s:%d in %s\n",
                     static_cast<int>(status), file, line, expression);
        throw GpuCheckFailure{};
    }
}
/// Check a CUDA or NPP expression and attach its source location.
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)


/**
 * @brief Look up the number of CUDA cores per streaming multiprocessor.
 * @param major Major compute capability version.
 * @param minor Minor compute capability version.
 * @return The matching count, or the last known count for an unknown version.
 */
inline int _ConvertSMVer2Cores(int major, int minor)
{
    // Defines for GPU Architecture types (using the SM version to determine
    // the # of cores per SM
    typedef struct
    {
        // 0xMm (hexidecimal notation), M = SM Major version,
        // and m = SM minor version
        int SM;
        int Cores;
    } sSMtoCores;

    sSMtoCores nGpuArchCoresPerSM[] = {
        {0x30, 192},
        {0x32, 192},
        {0x35, 192},
        {0x37, 192},
        {0x50, 128},
        {0x52, 128},
        {0x53, 128},
        {0x60, 64},
        {0x61, 128},
        {0x62, 128},
        {0x70, 64},
        {0x72, 64},
        {0x75, 64},
        {0x80, 64},
        {0x86, 128},
        {0x87, 128},
        {0x89, 128},
        {0x90, 128},
        {0xa0, 128},
        {0xa1, 128},
        {0xa3, 128},
        {0xa7, 128},
        {0xb0, 128},
        {0xc0, 128},
        {0xc1, 128},
        {-1, -1}};

    int index = 0;

    while (nGpuArchCoresPerSM[index].SM != -1)
    {
        if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor))
        {
            return nGpuArchCoresPerSM[index].Cores;
        }

        index++;
    }

    // If we don't find the values, we default use the previous one
    // to run properly
    printf(
        "MapSMtoCores for SM %d.%d is undefined."
        "  Default to use %d Cores/SM\n",
        major, minor, nGpuArchCoresPerSM[index - 1].Cores);
    return nGpuArchCoresPerSM[index - 1].Cores;
}

/**
 * @brief Look up the GPU architecture name for a CUDA compute capability.
 * @param major Major compute capability version.
 * @param minor Minor compute capability version.
 * @return A static architecture name. Unknown versions use the last named entry.
 */
inline const char *_ConvertSMVer2ArchName(int major, int minor)
{
    // Defines for GPU Architecture types (using the SM version to determine
    // the GPU Arch name)
    typedef struct
    {
        // 0xMm (hexidecimal notation), M = SM Major version,
        // and m = SM minor version
        int SM;
        const char *name;
    } sSMtoArchName;

    sSMtoArchName nGpuArchNameSM[] = {
        {0x30, "Kepler"},
        {0x32, "Kepler"},
        {0x35, "Kepler"},
        {0x37, "Kepler"},
        {0x50, "Maxwell"},
        {0x52, "Maxwell"},
        {0x53, "Maxwell"},
        {0x60, "Pascal"},
        {0x61, "Pascal"},
        {0x62, "Pascal"},
        {0x70, "Volta"},
        {0x72, "Xavier"},
        {0x75, "Turing"},
        {0x80, "Ampere"},
        {0x86, "Ampere"},
        {0x87, "Ampere"},
        {0x89, "Ada"},
        {0x90, "Hopper"},
        {0xa0, "Blackwell"},
        {0xa1, "Blackwell"},
        {0xa3, "Blackwell"},
        {0xa7, "Rubin"},
        {0xb0, "Blackwell"},
        {0xc0, "Blackwell"},
        {0xc1, "Blackwell"},
        {-1, "Graphics Device"}};

    int index = 0;

    while (nGpuArchNameSM[index].SM != -1)
    {
        if (nGpuArchNameSM[index].SM == ((major << 4) + minor))
        {
            return nGpuArchNameSM[index].name;
        }

        index++;
    }

    // If we don't find the values, we default to use the previous one
    // to run properly
    printf(
        "MapSMtoArchName for SM %d.%d is undefined."
        "  Default to use %s\n",
        major, minor, nGpuArchNameSM[index - 1].name);
    return nGpuArchNameSM[index - 1].name;
}

/**
 * @brief Rank eligible CUDA devices by estimated compute throughput.
 *
 * The score multiplies the number of streaming multiprocessors, cores per
 * multiprocessor, and reported clock rate. Devices in prohibited compute mode
 * are skipped. If the clock-rate query returns cudaErrorInvalidValue, its
 * multiplier is set to 1.
 *
 * @return CUDA device ordinal with the highest score.
 * @throws GpuCheckFailure If a checked CUDA Runtime call fails.
 * @note Exits with failure if no eligible device exists or the clock-rate query
 * returns an unexpected error.
 */
inline int gpuGetMaxGflopsDeviceId()
{
    int current_device = 0;
    int max_perf_device = 0;
    int device_count = 0;
    int devices_prohibited = 0;

    uint64_t max_compute_perf = 0;
    checkCudaErrors(cudaGetDeviceCount(&device_count));

    if (device_count == 0)
    {
        fprintf(stderr,
                "gpuGetMaxGflopsDeviceId() CUDA error:"
                " no devices supporting CUDA.\n");
        exit(EXIT_FAILURE);
    }

    // Find the best CUDA capable GPU device
    while (current_device < device_count)
    {
        int computeMode = -1, major = 0, minor = 0;
        checkCudaErrors(cudaDeviceGetAttribute(&computeMode, cudaDevAttrComputeMode, current_device));
        checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, current_device));
        checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, current_device));

        // If this GPU is not running on Compute Mode prohibited,
        // then we can add it to the list
        if (computeMode != cudaComputeModeProhibited)
        {
            const int cores_per_sm = _ConvertSMVer2Cores(major, minor);
            int SMCount = 0, clockRate = 0;
            checkCudaErrors(cudaDeviceGetAttribute(&SMCount, cudaDevAttrMultiProcessorCount, current_device));
            cudaError_t result = cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, current_device);
            if (result != cudaSuccess)
            {
                // If cudaDevAttrClockRate attribute is not supported we
                // set clockRate as 1, to consider GPU with most SMs and CUDA Cores.
                if (result == cudaErrorInvalidValue)
                {
                    clockRate = 1;
                }
                else
                {
                    fprintf(stderr, "CUDA error at %s:%d code=%u(%s) \n", __FILE__, __LINE__,
                            static_cast<unsigned int>(result), _cudaGetErrorEnum(result));
                    exit(EXIT_FAILURE);
                }
            }
            uint64_t compute_perf = (uint64_t)SMCount * cores_per_sm * clockRate;

            if (compute_perf > max_compute_perf)
            {
                max_compute_perf = compute_perf;
                max_perf_device = current_device;
            }
        }
        else
        {
            devices_prohibited++;
        }

        ++current_device;
    }

    if (devices_prohibited == device_count)
    {
        fprintf(stderr,
                "gpuGetMaxGflopsDeviceId() CUDA error:"
                " all devices have compute mode prohibited.\n");
        exit(EXIT_FAILURE);
    }

    return max_perf_device;
}

/**
 * @brief Select the highest-ranked CUDA device and report its architecture.
 * @param programName Program name used in the diagnostic output.
 * @throws GpuCheckFailure If a checked CUDA Runtime call fails.
 * @see gpuGetMaxGflopsDeviceId() for device ranking and termination conditions.
 */
inline void findCudaDevice(const char *programName)
{
    const int deviceId = gpuGetMaxGflopsDeviceId();
    checkCudaErrors(cudaSetDevice(deviceId));
    int major = 0;
    int minor = 0;
    checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId));
    checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, deviceId));
    printf("GPU Device %d: \"%s\" with compute capability %d.%d is used by %s\n\n",
           deviceId, _ConvertSMVer2ArchName(major, minor), major, minor, programName);
}
