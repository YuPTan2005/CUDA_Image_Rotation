"""
Desktop interface for convert_rotate_image and the CUDA NPP rotator.

Author: Tan Yu Ping
Last Updated: 2026-12-19
Version: 1.0
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
from convert_rotate_image import render_image

ENGINE = Path(__file__).resolve().parent / "my_npp.exe"


def preview(path: Path) -> Image.Image | None:
    """
    Read the content of an image file and return a Pillow Image object.

    Input:
    - path: The image file path to preview its content

    Output(s):
    - Pillow.Image.Image object of a png image's thumbnail
    - None for a PPM or PGM image
    """
    with Image.open(path, formats=["PNG", "PPM"]) as image:
        # Pillow uses the PPM format identifier for both PPM and PGM files.
        if image.format == "PPM":
            return None
        
        image.thumbnail((740, 390), Image.Resampling.LANCZOS)
        # Force Pillow to read the file's content if image already fit thumbnnail size
        return image.copy()

def process(source: Path, staged_result: Path, angle: float | None) -> Image.Image | None:
    """
    Perform file format conversion or image rotation, then return the
    Pillow.Image.Image object that contains the processed image data.

    Input(s):
    - source: The path leading to the input image file to be processed
    - staged_result: The folder to store the intermediate files
    - angle: The float value to be applied on rotation angle, None if 
             doing conversion

    Output(s):
    - Pillow.Image.Image object of the image stored at staged_result after
      image processing
    - None if the processed image file at staged_result path is ppm format
    """
    render_image(source, staged_result, angle=angle, rotation_exe=ENGINE)
    return preview(staged_result)

class Studio:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.source: Path | None = None
        self.output : Path | None = None
        # Store the last updated time of an output file
        self.last_update = {}
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.pending: tuple[int, Path, Path, float | None] | None = None
        # Keep track of every rotate version to ensure the rotation angle
        # matches the resulting image
        self.version = 0
        self.last_angle = 0

        # Start configuring the windows' widget and UI
        root.title("Image Rotation & Conversion")
        root.minsize(800, 690)
        root.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(2, weight=1)

        ttk.Label(panel, text="Image Rotation & Conversion", font=("Segoe UI", 17, "bold")).grid(
            row=0, columnspan=3, sticky="w", pady=(0, 12))

        # Select input image file feature widget
        ttk.Button(panel, text="Open image...", command=self.browse).grid(row=1, column=0)
        self.filename = ttk.Label(panel, text="Choose a PNG, PPM, or PGM file", wraplength=610)
        self.filename.grid(row=1, column=1, columnspan=2, sticky="w", padx=12)

        # Widget to show the result png image
        self.canvas = tk.Label(panel, bg="#192432", fg="white", text="Image preview")
        self.canvas.grid(row=2, columnspan=3, sticky="nsew", pady=12)

        self.status = ttk.Label(panel, text="Ready", wraplength=740)
        self.status.grid(row=3, columnspan=3, sticky="w")

        # Rotation angle slider input
        ttk.Label(panel, text="Rotation in degrees; Moving the slider automatically saves the result").grid(
            row=4, columnspan=3, sticky="w", pady=(12, 0))
        self.slider = tk.Scale(panel, from_=0, to=360, resolution=30, tickinterval=30,
                               orient="horizontal", highlightthickness=0, command=self.slide,
                               activebackground="#167498", state="disabled")
        self.slider.grid(row=5, columnspan=3, sticky="ew")

        ttk.Button(panel, text="Set output path", command=self.choose_output).grid(row=6, column=0)
        self.destination = ttk.Label(panel, wraplength=700)
        self.destination.grid(row=6, column=1, sticky="w", padx=10, pady=10)

        self.convert = ttk.Button(panel, text="Convert", command=lambda: self.request(None), state="disabled")
        self.convert.grid(row=6, column=2, sticky="e")
    
    def display(self, image: Image.Image | None) -> bool:
        """
        Turn the Pillow Image object to a Tkinter-compatible object and
        re-configure the canvas' options to display the image.

        Input:
        - image: The Pillow.Image.Image object to be displayed its contents

        Return:
        - True if the image's content has successfully be displayed, else False
        """
        if image:
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.configure(image=self.photo, text="")
            return True
        else:
            self.canvas.configure(image="", text="Convert this image to PNG to preview it.")
            return False

    def browse(self):
        """
        Ask for a PNG, PPM, or PGM file, then set a default output path.
        """
        name = filedialog.askopenfilename(filetypes=[("PNG, PPM, and PGM images", ("*.png", "*.ppm", "*.pgm"))])
        if name:
            self._load(Path(name))
    
    def _load(self, path: Path):
        """
        Load an image from the file path given and display it in the canvas 
        if the file's format is png, then allow operations to be performed 
        on the image.

        Input:
        - path: Image file path to be loaded
        """
        self.source = path
        self.last_update.clear()
        self.filename.configure(text=str(path))
        self.slider.set(0)

        try:
            if self.display(preview(path)):
                self.convert.configure(text="Convert", state="disabled")
                self.slider.configure(state="normal")
                self.set_output(None, True)
            else:
                self.convert.configure(text="Convert to PNG", state="normal")
                self.slider.configure(state="disabled")
                self.set_output(path.with_suffix(".png"), True)

        except Exception as error:
            messagebox.showerror("Cannot open image", str(error))
            return
    
    def choose_output(self):
        """
        Ask users to choose a file path to save the output image.
        """
        if self.source is None or self.output is None:
            messagebox.showinfo("Rotation output", "Open an image for input first.")
            return
        
        name = filedialog.asksaveasfilename(initialdir=self.output.parent, initialfile=self.output.name,
                                            defaultextension=".png", filetypes=[("PNG", "*.png")],
                                            confirmoverwrite=False)
        if name:
            self.set_output(Path(name))

    def set_output(self, path: Path | None, default=False):
        """
        Assign a path for the output image only if the input image 
        has already been set. 
        
        Input(s): 
        - path: The path leading to the file to store the result. 
                Pass None for the default rotated image path.
        - default: True if using a default file path, else False.
                   Mainly for the output path text.
        """
        if not self.source:
            return
        path = path or self.source.with_name(self.source.stem + "_rotated.png")
        if (path.suffix.lower() != ".png" and path.suffix.lower() != ".ppm"):
            messagebox.showerror("Invalid destination file format.")
            return
        elif path.resolve() == self.source.resolve():
            messagebox.showerror("Choose a PNG path different from the source.")
            return
        
        self.version += 1
        self.pending = None
        self.output = path

        dest_path_str = str(path) if not default else "Default output path: " + str(path)
        self.destination.configure(text=dest_path_str)
        self.status.configure(text="Ready; Rotate or convert the original image")

    def slide(self, value: str):
        """
        Call the request function if angle is different from the last request's angle.
        """
        angle = int(value)
        if angle != self.last_angle:
            self.last_angle = angle
            self.request(angle)
    
    def request(self, angle: float | None):
        """
        Set the output path and run the start method to process the image.
        """
        try:
            if self.source is None:
                raise ValueError("No image file is given for input")

            self.version += 1
            self.pending = None
            
            if self.output is None:
                messagebox.showerror("Invalid output path", "Output path is None.")
                return
            else:
                target = self.output

            # Do checkings for the output file path
            if target.exists():
                if target.samefile(self.source):
                    raise ValueError("The output would overwrite the input image.")
                if self.last_update.get(target) != target.stat().st_mtime_ns:
                    if not messagebox.askyesno("Replace existing file?", f"Replace {target}?"):
                        self.status.configure(text="Cancelled")
                        return
                    self.last_update[target] = target.stat().st_mtime_ns
            
            self.pending = (self.version, self.source, target, angle)
            self.status.configure(text="Converting..." if angle is None else f"Rotating to {angle}°...")
            self._start()
        except (OSError, ValueError) as error:
            self.fail(error)

    def _start(self):
        """
        Start image processing by creating a thread for the task at the background,
        then keep prompting for the task status to check if it's done. Once the process
        is completed, the image is saved to the intended output path and displayed on
        the canvas.
        """
        # Don't start a new process while doing last process or no jobs have been set
        if self.busy or not self.pending:
            return
        
        version, source, target, angle = self.pending
        self.pending = None
        try:
            folder = TemporaryDirectory(dir=target.parent, prefix=".image_tmp-")
        except OSError as error:
            self.fail(error)
            return
        staged_result = Path(folder.name) / ("result" + target.suffix)
        self.busy = True
        task = self.pool.submit(process, source, staged_result, angle)

        def finish():
            """
            Recursive function mainly used to poll the background job
            and display its result once it's done.
            """
            if not task.done():
                self.root.after(25, finish)
                return
            self.busy = False
            try:
                with folder:
                    if version == self.version:
                        image = task.result()
                        if target.exists() and target.stat().st_mtime_ns != self.last_update.get(target):
                            raise ValueError("The destination changed during processing. Please try again.")
                        staged_result.replace(target)
                        self.last_update[target] = target.stat().st_mtime_ns

                        if angle is None:
                            label = "Converted"
                            self._load(target)
                        else:
                            self.last_angle = angle
                            label = f"Rotated {angle}°"
                            self.display(image)
                        
                        self.status.configure(text=f"{label} input image. Output saved to {target}")

            except Exception as error:
                self.fail(error)

            # Start another task if there is any
            self._start()

        finish()
    
    def fail(self, error: Exception):
        """
        Display the errors passed in on the widgets and messagebox.

        Input:
        - error: The errors from any processes
        """
        self.status.configure(text="Could not save the image")
        detail = str(error)
        if isinstance(error, CalledProcessError):
            detail = error.stderr.decode(errors="replace") or detail
        messagebox.showerror("Processing failed", detail)

    def close(self):
        """
        Wait until no processes running at the background to do cleanups 
        for the thread execution pool and remove the current window.
        """
        self.version += 1
        self.pending = None
        if self.busy:
            self.root.withdraw()
            self.root.after(50, self.close)
        else:
            self.pool.shutdown()
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
