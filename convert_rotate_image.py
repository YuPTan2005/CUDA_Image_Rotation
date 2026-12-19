"""
Rotate a PNG with the CUDA NPP executable, or convert an existing PPM to PNG.

Author: Tan Yu Ping
Last updated: 2026-12-14
Version: 1.0
"""

import argparse
import math
from pathlib import Path
from PIL import Image
import subprocess
from tempfile import TemporaryDirectory


def exe_path_check(path_str: str) -> Path:
    """
    Check if correct file format is passed as command line argument.
    Mainly used for the type parameter of argparse.add_argument method.

    Input(s):
    - path_str: File path in string datatype to be checked

    Return(s): The original file path as a Path object if it passes the checks
    """
    path = Path(path_str)
    if path.suffix.lower() != ".exe":
        raise argparse.ArgumentTypeError(f"Expected an .exe file, got {path.name!r}")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Executable file not found: {path}")

    return path

def rotate_to_ppm(input_path: Path, angle: float, 
                  work_dir: Path, rotation_exe: Path) -> Path:
    """
    Receive a png file path and pass it to the rotation program. It will wait
    until the rotation program has finished before returning.

    Input(s):
    - input_path: The file path to the png file to be rotated
    - angle: Degrees in float value representing the anticlockwise rotation angle to be
            applied on the input image
    - work_dir: A directory to store the ppm files and a staged png file
    - rotation_exe: A file path leading to the executable file that performs rotation

    Return(s): The ppm file path leading to the rotated image
    """
    rotation_exe = rotation_exe.resolve()

    # Hardcoded temporary ppm file paths
    input_ppm = work_dir / "input.ppm"
    output_ppm = work_dir / "rotated.ppm"

    with Image.open(input_path, formats=["PNG"]) as image:
        image.convert("RGB").save(input_ppm, format="PPM")

    # The executable resolves the input filename from its working directory.
    subprocess.run(
        [
            str(rotation_exe),
            f"--file={input_ppm.name}",
            f"--outfile={output_ppm.name}",
            f"--angle={angle}",
        ],
        cwd=work_dir,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
    )

    return output_ppm

def render_image(source: Path, destination: Path, angle: float | None = None, 
                rotation_exe: Path | None = None):
    """
    Performs file format conversion using ppm image file or image rotation process
    using png image file, then write the output image as png file at destination.

    Input(s):
    - source: The path leading to image data
    - destination: The path for writing the output png file
    - angle (optional): Angle in degree value to perform rotation. Omit if
                        doing conversion.
    - rotation_exe (optional): Path leading to an executable file that performs
                            image rotation. Omit if doing conversion.
    """
    if angle is not None and rotation_exe is not None:
        source = rotate_to_ppm(source, angle, destination.parent, rotation_exe)
    
    with Image.open(source, formats=["PPM"]) as image:
        image.save(destination, format="PNG")


def main():
    parser = argparse.ArgumentParser(description="Rotate PNG images with CUDA NPP.")
    commands = parser.add_subparsers(dest="command", required=True)

    rotate = commands.add_parser("rotate", help="Rotate a PNG and save the result as PNG.")
    rotate.add_argument("--file", required=True, type=Path, help="Input PNG path.")
    rotate.add_argument("--exeFile", required=True, type=exe_path_check,
                        help="Path leading to the exe file to execute rotation operations.")
    rotate.add_argument("--angle", default=180.0, type=float, help="Rotation angle in degrees.")
    rotate.add_argument("--output", type=Path, help="Output path. Defaults to <input>_rotated.png.")

    convert = commands.add_parser("convert", help="Convert a PPM to a PNG with the same basename.")
    convert.add_argument("--file", required=True, type=Path, help="Input PPM path.")

    args = parser.parse_args()
    input_path = args.file.absolute()
    if args.command == "rotate":
        if not math.isfinite(args.angle):
            rotate.error("--angle must be a finite number.")
        output_path = (args.output or input_path.with_name(f"{input_path.stem}_rotated.png")).absolute()
        if output_path.suffix.lower() != ".png":
            rotate.error("--output must end in .png.")
    else:
        output_path = input_path.with_suffix(".png")

    try:
        if input_path.resolve() == output_path.resolve():
            parser.error("Choose an output path that differs from the input path.")

        # Create a temporary directory to work on intermediate ppm files
        with TemporaryDirectory(prefix=".rotate-image-", dir=output_path.parent) as directory:
            work_dir = Path(directory)
            staged_png = work_dir / "output.png"
            if args.command == "rotate":
                render_image(input_path, staged_png, angle=args.angle, rotation_exe=args.exeFile)
            else:
                render_image(input_path, staged_png)
            staged_png.replace(output_path)

    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Image rotation failed (exit code {error.returncode}).\n"
                       + error.stderr.decode(errors="replace"))
    except OSError as error:
        parser.exit(1, f"Could not process image: {error}\n")

    print(f"Saved PNG to {output_path}\n")


if __name__ == "__main__":
    main()
