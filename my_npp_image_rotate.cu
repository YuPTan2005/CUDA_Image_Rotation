/**
 * @file my_npp_image_rotate.cu
 * @brief Rotate an image on an NVIDIA GPU using NPP and write an RGB PPM.
 *
 * The program reads binary PGM and PPM images with one-byte samples.
 * Rotation angles are supplied in degrees. The device is selected using
 * an estimate of compute throughput.
 *
 * Build with nvcc and a supported C++17 or newer host compiler. Pass
 * -std=c++17 if the build environment defaults to an older language standard.
 * The MSVC linker directive below selects nppig.lib on Windows.
 *
 * NPP workflow reference: NasserG1/CUDA-Image-Processing, imageRotationNPP.cpp.
 * https://github.com/NasserG1/CUDA-Image-Processing/blob/main/src/imageRotationNPP.cpp
 * The reference file carries Copyright (c) 2019, NVIDIA CORPORATION.
 * See THIRD_PARTY_NOTICES.txt for the upstream notice.
 *
 * @author Tan Yu Ping
 * @date 2026-12-14
 * @version 1.0
 */

#include "npp_arch_helper.cuh"
#include "pgm_ppm_io.cuh"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <npp.h>

#ifdef _MSC_VER
#pragma comment(lib, "nppig.lib")
#endif

namespace {

struct Options
{
    const char *input;
    const char *output;
    float angle;
};

/**
 * @brief Find the first command-line value for an option written as --name=value.
 * @param argc Number of command-line arguments, including the program name.
 * @param argv Command-line argument strings.
 * @param name Option name without leading hyphens. Matching is case-insensitive.
 * @return A pointer into the matching argument after the equals sign, or nullptr
 * if the option is absent. The pointer remains valid while the argument string exists.
 */
const char *findOption(int argc, const char *const *argv, const char *name)
{
    const std::size_t length = std::strlen(name);
    for (int i = 1; i < argc; ++i)
    {
        const char *option = argv[i];
        while (*option == '-')
        {
            ++option;
        }
        if (_strnicmp(option, name, length) == 0 && option[length] == '=')
        {
            return option + length + 1;
        }
    }
    return nullptr;
}

/**
 * @brief Parse the input path, output path, and rotation angle in degrees.
 * @param argc Number of command-line arguments, including the program name.
 * @param argv Command-line argument strings.
 * @param[out] options Parsed options. The path pointers refer to strings in argv.
 * @return true if both paths are nonempty and the angle is a finite number,
 * false after printing a diagnostic if validation fails.
 */
bool parseOptions(int argc, const char *const *argv, Options &options)
{
    if (argc != 4)
    {
        std::fprintf(stderr, "Usage: %s --file=<path> --outfile=<path> --angle=<degrees>\n", argv[0]);
        return false;
    }

    options.input = findOption(argc, argv, "file");
    if (options.input == nullptr || *options.input == '\0')
    {
        std::fprintf(stderr, "Specify the input as --file=[path]\n");
        return false;
    }

    options.output = findOption(argc, argv, "outfile");
    if (options.output == nullptr || *options.output == '\0')
    {
        std::fprintf(stderr, "Specify the output as --outfile=[path]\n");
        return false;
    }

    const char *angle = findOption(argc, argv, "angle");
    if (angle != nullptr)
    {
        try
        {
            std::size_t parsed = 0;
            options.angle = std::stof(angle, &parsed);
            if (angle[parsed] == '\0' && std::isfinite(options.angle))
            {
                return true;
            }
        }
        catch (const std::logic_error &)
        {
            // Report invalid text and out-of-range values below.
        }
    }

    std::fprintf(stderr, "Specify the angle as --angle=[degrees]\n");
    return false;
}

struct RotatedImage
{
    int width;
    int height;
    std::vector<unsigned char> pixels;
};

/**
 * @brief Rotate a packed RGB image on the current CUDA device using NPP.
 * @param pixels Source pixels in host memory, with three bytes per pixel
 * and no padding between rows.
 * @param srcSize Source width and height in pixels.
 * @param angle Rotation angle in degrees.
 * @pre A CUDA device is selected, srcSize has positive dimensions, and angle is finite.
 * @return Output dimensions and packed RGB pixels in host memory. The output
 * canvas covers the rotated bounds and starts with a black background.
 * @throws GpuCheckFailure If a checked CUDA or NPP call fails.
 * @throws std::runtime_error If the output dimensions or row pitches exceed NPP limits.
 */
RotatedImage rotateImage(const unsigned char *pixels, NppiSize srcSize, float angle)
{
    const NppiRect srcRoi{0, 0, srcSize.width, srcSize.height};

    double bounds[2][2]{};
    checkCudaErrors(nppiGetRotateBound(srcRoi, bounds, angle, 0.0, 0.0));

    const double left = std::floor(bounds[0][0]);
    const double top = std::floor(bounds[0][1]);
    const double width = std::ceil(bounds[1][0]) - left + 1;
    const double height = std::ceil(bounds[1][1]) - top + 1;
    constexpr int maxDimension = (std::numeric_limits<int>::max)();
    if (width < 1 || width > maxDimension || height < 1 || height > maxDimension)
    {
        throw std::runtime_error("Rotated image dimensions exceed the NPP limit.");
    }
    const NppiRect dstRoi{0, 0, static_cast<int>(width), static_cast<int>(height)};

    const std::size_t srcRowBytes = ppm::rgbChannels * static_cast<std::size_t>(srcSize.width);
    const std::size_t dstRowBytes = ppm::rgbChannels * static_cast<std::size_t>(dstRoi.width);

    // Memory allocation for the source and device and transfer data
    Npp8u *deviceSrc = nullptr;
    Npp8u *deviceDst = nullptr;
    std::size_t srcPitch = 0;
    std::size_t dstPitch = 0;

    const auto freeDevice = [](Npp8u* ptr) { cudaFree(ptr); };
    std::unique_ptr<Npp8u, decltype(freeDevice)> srcOwner(nullptr, freeDevice);
    std::unique_ptr<Npp8u, decltype(freeDevice)> dstOwner(nullptr, freeDevice);

    checkCudaErrors(cudaMallocPitch(&deviceSrc, &srcPitch, srcRowBytes, srcSize.height));
    srcOwner.reset(deviceSrc);
    checkCudaErrors(cudaMallocPitch(&deviceDst, &dstPitch, dstRowBytes, dstRoi.height));
    dstOwner.reset(deviceDst);

    if (srcPitch > (std::numeric_limits<int>::max)() ||
        dstPitch > (std::numeric_limits<int>::max)())
    {
        throw std::runtime_error("Image row stride exceeds the NPP limit.");
    }

    checkCudaErrors(cudaMemcpy2D(deviceSrc, srcPitch, pixels, srcRowBytes,
                        srcRowBytes, srcSize.height, cudaMemcpyHostToDevice));

    // Fill the background pixels that rotation leaves untouched.
    checkCudaErrors(cudaMemset2D(deviceDst, dstPitch, 0, dstRowBytes, dstRoi.height));

    // Rotation operations setup and execution
    NppStreamContext context{};
    cudaDeviceProp device{};
    checkCudaErrors(cudaGetDevice(&context.nCudaDeviceId));
    checkCudaErrors(cudaGetDeviceProperties(&device, context.nCudaDeviceId));
    context.hStream = nullptr;
    context.nStreamFlags = cudaStreamDefault;
    context.nMultiProcessorCount = device.multiProcessorCount;
    context.nMaxThreadsPerMultiProcessor = device.maxThreadsPerMultiProcessor;
    context.nMaxThreadsPerBlock = device.maxThreadsPerBlock;
    context.nSharedMemPerBlock = device.sharedMemPerBlock;
    context.nCudaDevAttrComputeCapabilityMajor = device.major;
    context.nCudaDevAttrComputeCapabilityMinor = device.minor;

    checkCudaErrors(nppiRotate_8u_C3R_Ctx(
        deviceSrc, srcSize, static_cast<int>(srcPitch), srcRoi,
        deviceDst, static_cast<int>(dstPitch), dstRoi,
        angle, -left, -top, NPPI_INTER_LINEAR, context
    ));
    
    checkCudaErrors(cudaStreamSynchronize(context.hStream));

    RotatedImage result{dstRoi.width, dstRoi.height,
                        std::vector<unsigned char>(dstRowBytes * dstRoi.height)};
    checkCudaErrors(cudaMemcpy2D(result.pixels.data(), dstRowBytes, deviceDst, dstPitch,
                                 dstRowBytes, dstRoi.height, cudaMemcpyDeviceToHost));
    return result;
}

} // namespace

/**
 * @brief Load an image, rotate it on the selected CUDA device, and save an RGB PPM.
 * @param argc Number of command-line arguments, including the program name.
 * @param argv Command-line arguments containing --file, --outfile, and --angle.
 * @return EXIT_SUCCESS after the output file is written and closed successfully,
 * or EXIT_FAILURE if an error occurs.
 */
int main(int argc, char *argv[]) try
{
    std::printf("%s Starting...\n\n", argv[0]);

    Options options{};
    if (!parseOptions(argc, argv, options))
    {
        return EXIT_FAILURE;
    }

    const std::string inputPath = ppm::findInputPath(options.input);
    if (inputPath.empty())
    {
        std::fprintf(stderr, "Error: Invalid input path %s.\n", options.input);
        return EXIT_FAILURE;
    }

    unsigned char *pixels = nullptr;
    unsigned int width = 0;
    unsigned int height = 0;
    if (!ppm::loadRgbImage(inputPath.c_str(), &pixels, &width, &height))
    {
        std::fprintf(stderr, "Error: Unable to load image %s.\n", inputPath.c_str());
        return EXIT_FAILURE;
    }
    std::unique_ptr<unsigned char, decltype(&std::free)> input(pixels, &std::free);

    if (width > (std::numeric_limits<int>::max)() || height > (std::numeric_limits<int>::max)())
    {
        std::fprintf(stderr, "Error: Image dimensions exceed the NPP limit.\n");
        return EXIT_FAILURE;
    }

    findCudaDevice(argv[0]);
    const NppiSize size{static_cast<int>(width), static_cast<int>(height)};
    const auto rotated = rotateImage(input.get(), size, options.angle);
    if (!ppm::saveRgbImage(options.output, rotated.width, rotated.height, rotated.pixels))
    {
        std::fprintf(stderr, "Error: Unable to write image %s.\n", options.output);
        return EXIT_FAILURE;
    }

    std::printf("Output is stored at %s\n", options.output);
    return EXIT_SUCCESS;
}
catch (const GpuCheckFailure &)
{
    return EXIT_FAILURE;
}
catch (const std::exception &error)
{
    std::fprintf(stderr, "Error: %s\n", error.what());
    return EXIT_FAILURE;
}
