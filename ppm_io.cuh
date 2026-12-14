/**
 * @file ppm_io.cuh
 * @brief Read binary PGM and PPM images and write packed RGB data as a P6 PPM.
 *
 * The reader expects one byte per sample. Grayscale input is expanded to
 * three RGB channels, and the writer emits one byte per channel.
 *
 * The reader and RGB loader were adapted from NVIDIA CUDA Samples,
 * Common/helper_image.h.
 * https://github.com/NVIDIA/cuda-samples/blob/master/Common/helper_image.h
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * See THIRD_PARTY_NOTICES.txt for the upstream license and disclaimer.
 *
 * @author Tan Yu Ping (local implementation and modifications)
 * @date 2026-12-14
 * @version 1.0
 */


#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ppm {

/// Number of channels in a packed RGB pixel.
inline constexpr std::size_t rgbChannels = 3;

/**
 * @brief Read packed one-byte samples from a binary P5 PGM or P6 PPM file.
 * @param[in] file Path to the input image.
 * @param[in,out] data Address of a buffer pointer. If the pointer is null,
 * this function allocates the buffer with malloc. Otherwise the caller must
 * provide enough storage for the dimensions and channel count in the file.
 * @param[in,out] w Buffer width in pixels, or a destination for the file width.
 * @param[in,out] h Buffer height in pixels, or a destination for the file height.
 * @param[out] channels Number of channels in the file, either 1 or 3 on success.
 * @return true if the expected raster bytes were read, false on failure.
 * @note The caller owns any newly allocated buffer and must free it, even if
 * a subsequent read fails.
 */
inline bool readNetpbm(const char *file, unsigned char **data, unsigned int *w,
                      unsigned int *h, unsigned int *channels)
{
    FILE *fp = NULL;

    if (fopen_s(&fp, file, "rb") != 0)
    {
        std::cerr << "readNetpbm() : Failed to open file: " << file << std::endl;
        return false;
    }

    std::unique_ptr<FILE, decltype(&std::fclose)> fileOwner(fp, &std::fclose);

    // check header
    constexpr int headerBufferSize = 64;
    char header[headerBufferSize];

    if (fgets(header, headerBufferSize, fp) == NULL)
    {
        std::cerr << "readNetpbm() : reading PGM header returned NULL" << std::endl;
        return false;
    }

    if (strncmp(header, "P5", 2) == 0)
    {
        *channels = 1;
    }
    else if (strncmp(header, "P6", 2) == 0)
    {
        *channels = rgbChannels;
    }
    else
    {
        std::cerr << "readNetpbm() : File is not a PPM or PGM image" << std::endl;
        *channels = 0;
        return false;
    }

    // parse header, read maxval, width and height
    unsigned int width = 0;
    unsigned int height = 0;
    unsigned int maxval = 0;
    unsigned int i = 0;

    while (i < 3)
    {
        if (fgets(header, headerBufferSize, fp) == NULL)
        {
            std::cerr << "readNetpbm() : reading PGM header returned NULL"
                      << std::endl;
            return false;
        }

        if (header[0] == '#')
        {
            continue;
        }

        if (i == 0)
        {
            i += sscanf(header, "%u %u %u", &width, &height, &maxval);
        }
        else if (i == 1)
        {
            i += sscanf(header, "%u %u", &height, &maxval);
        }
        else if (i == 2)
        {
            i += sscanf(header, "%u", &maxval);
        }
    }

    constexpr auto maxBytes = (std::numeric_limits<std::size_t>::max)();
    if (width == 0 || height == 0 || height > maxBytes / width / *channels)
    {
        std::cerr << "readNetpbm() : Invalid image dimensions." << std::endl;
        return false;
    }
    const std::size_t byteCount = static_cast<std::size_t>(width) * height * *channels;

    if (*data != nullptr)
    {
        if (*w != width || *h != height)
        {
            std::cerr << "readNetpbm() : Invalid image dimensions." << std::endl;
            return false;
        }
    }
    else
    {
        *data = static_cast<unsigned char *>(malloc(byteCount));
        if (*data == nullptr)
        {
            std::cerr << "readNetpbm() : Unable to allocate image buffer." << std::endl;
            return false;
        }
        *w = width;
        *h = height;
    }

    if (fread(*data, 1, byteCount, fp) != byteCount)
    {
        std::cerr << "readNetpbm() read data returned error." << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Resolve an input name against the current working directory.
 * @param filename Input name. Empty names, colons, and forward slashes are rejected.
 * @return The resolved path if the file can be opened for reading, or an empty string.
 * @throws std::filesystem::filesystem_error If the current directory cannot be obtained.
 */
inline std::string findInputPath(const std::string &filename)
{
    if (filename.empty() || filename.find_first_of("/:") != std::string::npos)
    {
        return {};
    }

    const auto cwd = std::filesystem::current_path();
    const std::string imagePath = (cwd / filename).string();
    FILE *fp = nullptr;
    if (fopen_s(&fp, imagePath.c_str(), "rb") != 0)
    {
        return {};
    }

    fclose(fp);
    return imagePath;
}

/**
 * @brief Load a P5 PGM or P6 PPM as packed RGB bytes.
 * @param[in] file Path to the input image.
 * @param[out] data Address of the output pointer. The caller must free the
 * buffer with std::free after a successful load.
 * @param[out] w Image width in pixels.
 * @param[out] h Image height in pixels.
 * @return true on success, false if reading or allocating the image fails.
 */
inline bool loadRgbImage(const char *file, unsigned char **data, unsigned int *w, unsigned int *h)
{
    unsigned char *idata = nullptr;
    unsigned int channels = 0;
    const bool loaded = readNetpbm(file, &idata, w, h, &channels);
    std::unique_ptr<unsigned char, decltype(&std::free)> input(idata, &std::free);
    if (!loaded)
    {
        return false;
    }

    const std::size_t pixelCount = static_cast<std::size_t>(*w) * *h;
    constexpr std::size_t bytesPerPixel = rgbChannels;
    if (pixelCount > (std::numeric_limits<std::size_t>::max)() / bytesPerPixel)
    {
        return false;
    }
    *data = static_cast<unsigned char *>(std::malloc(pixelCount * bytesPerPixel));
    if (*data == nullptr)
    {
        return false;
    }

    const unsigned char *src = input.get();
    unsigned char *dst = *data;
    if (channels == 1)
    {
        for (std::size_t i = 0; i < pixelCount; i++)
        {
            const unsigned char gray = *src++;
            *dst++ = gray;
            *dst++ = gray;
            *dst++ = gray;
        }
    }
    else
    {
        for (std::size_t i = 0; i < pixelCount; i++)
        {
            *dst++ = *src++;
            *dst++ = *src++;
            *dst++ = *src++;
        }
    }

    return true;
}

/**
 * @brief Write packed RGB pixels as a binary P6 PPM file.
 * @param path Destination path. An existing file at that path is overwritten.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param pixels Packed RGB bytes in row order.
 * @pre Dimensions are positive and pixels contains width * height * rgbChannels bytes.
 * @return true if the header and raster were written and the file closed successfully.
 */
inline bool saveRgbImage(const char *path, int width, int height,
                         const std::vector<unsigned char> &pixels)
{
    FILE *file = nullptr;
    if (fopen_s(&file, path, "wb") != 0)
    {
        return false;
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> output(file, &std::fclose);

    if (std::fprintf(file, "P6\n%d %d\n255\n", width, height) < 0 ||
        std::fwrite(pixels.data(), sizeof(pixels[0]), pixels.size(), file) != pixels.size())
    {
        return false;
    }

    // Check the final flush, which can fail after a buffered write succeeds.
    return std::fclose(output.release()) == 0;
}

} // namespace ppm
