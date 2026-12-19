# ImageStudio

ImageStudio is a Windows desktop app for rotating PNG images on an NVIDIA GPU and converting PPM or PGM images to PNG. It uses Tkinter for the interface, Pillow for image conversion and previews, and NVIDIA Performance Primitives (NPP) for GPU rotation.

## Use the desktop app

Open `ImageStudio.exe` from this folder. The packaged app includes Python, Pillow, Tkinter, and the CUDA rotation helper. Rotation requires a CUDA-capable NVIDIA GPU, a compatible driver, and the CUDA/NPP runtime libraries used by the build. Format conversion runs on the CPU.

### Rotate a PNG

1. Click **Open image...** and select a PNG.
2. Use **Set output path** if you want to choose where to save the rotated PNG. The default is `<input name>_rotated.png` beside the input.
3. Move the slider to the desired angle. It ranges from 0° to 360° in 30° steps. Changing the angle starts a background job, saves the result, and updates the preview.

Each rotation starts from the selected input image and reuses the same output path. If the destination already exists, the app asks for confirmation before replacing it unless it already recognizes that version of the file.

### Convert a PPM or PGM to PNG

1. Click **Open image...** and select a PPM or PGM.
2. Click **Convert to PNG**. By default, `photo.ppm` or `photo.pgm` becomes `photo.png` in the same folder. Use **Set output path** before converting to choose a different destination.
3. The app opens the converted PNG and enables the rotation slider.

The desktop app previews PNG files. Convert a PPM or PGM first to preview or rotate it in the app.

## Run from source or the command line

Run the following PowerShell commands from current directory. Use Python 3.10 or newer with Tkinter and install Pillow into the same Python environment. Keep `my_npp.exe` next to `image_studio.py` for desktop rotation.

```powershell
python -m pip install Tkinter
python -m pip install Pillow
python image_studio.py
```

The Python command-line tool supports the same conversion and rotation operations. Replace the example input paths with your own files.

```powershell
python convert_rotate_image.py convert --file .\photo.ppm
python convert_rotate_image.py rotate --file .\photo.png --exeFile .\my_npp.exe --angle 90 --output .\result.png
```

`convert` writes a PNG with the same base name and directory as the input. For `rotate`, the angle is in degrees and defaults to 180°. If you omit `--output`, the command writes `<input name>_rotated.png` beside the input. The output directory must already exist. The Python CLI replaces any existing file at the destination, so choose a new output name if you want to keep the old result.

### Run the CUDA helper directly

From a directory containing both the helper and an input image, run:

```powershell
.\my_npp.exe --file=photo.ppm --outfile=photo_rotated.ppm --angle=90
```

The helper reads binary P6 PPM and P5 PGM images with one-byte samples and writes a binary RGB PPM. Supply the input filename relative to the current working directory, as in the example. The Python wrapper handles this by creating a temporary PPM before calling the helper.

## Build the Windows executables

### CUDA rotation helper

Install the NVIDIA CUDA Toolkit with NPP and a compatible Microsoft C++ build toolset. Open a Visual Studio Developer PowerShell so that `cl.exe` is available, then run the following from `my_image_rotate`. The source uses C++17 and directs the MSVC linker to use `nppig.lib`.

```powershell
nvcc -std=c++17 .\my_npp_image_rotate.cu -o .\my_npp.exe
```

### Desktop app

With `my_npp.exe` in the project folder, install the Python build dependencies and run PyInstaller from that folder.

```powershell
python -m pip install Pillow PyInstaller
python -m PyInstaller --onefile --windowed --name ImageStudio --distpath . --add-binary "my_npp.exe:." image_studio.py
```

The build writes `ImageStudio.exe` to the current folder and bundles the current copy of `my_npp.exe`. If you change the CUDA source, rebuild the helper before packaging the desktop app. Close any running copy of ImageStudio before rebuilding over it.

PyInstaller also generates `ImageStudio.spec` and `build/ImageStudio/`. You can remove the intermediate build folder once packaging finishes. The command above also regenerates the spec file, so you only need to keep it if you customize it or build from it directly.

## Project files

| File | Purpose |
| --- | --- |
| [`image_studio.py`](image_studio.py) | Tkinter interface, previews, and background job handling |
| [`convert_rotate_image.py`](convert_rotate_image.py) | Python CLI and shared image conversion and rotation workflow |
| [`my_npp_image_rotate.cu`](my_npp_image_rotate.cu) | CUDA/NPP rotation and native command-line entry point |
| [`npp_arch_helper.cuh`](npp_arch_helper.cuh) | CUDA device selection and CUDA/NPP error checks |
| [`ppm_io.cuh`](ppm_io.cuh) | Binary PGM/PPM input and RGB PPM output |
| [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) | Upstream references, copyright notices, and redistribution terms |

## Credits

Project author: Tan Yu Ping, assisted by ChatGPT. Portions of the CUDA helpers were adapted from NVIDIA CUDA Samples. The NPP rotation workflow references `imageRotationNPP.cpp` from NasserG1/CUDA-Image-Processing. See [Third-party notices](THIRD_PARTY_NOTICES.txt) for the upstream sources and terms.
