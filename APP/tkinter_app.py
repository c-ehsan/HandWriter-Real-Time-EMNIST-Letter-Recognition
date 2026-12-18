"""
EMNIST Handwriting GUI
---------------------
Full, ready-to-run Tkinter app that lets the user draw a letter with the mouse,
preprocesses the drawing to EMNIST/MNIST-style 28x28 input, loads a Keras model
(.h5 / SavedModel) and shows top predictions with confidences.

This file contains detailed inline comments explaining each line/block.
If your model is PyTorch, see the notes at the bottom of this file for how to
adapt the `predict()` function.

Usage:
    python emnist_tkinter_gui.py

Dependencies:
    pip install numpy pillow tensorflow
    (tkinter usually ships with Python; if not, install via OS package manager)

Save the trained Keras model as 'emnist_model.h5' next to this script or use
Load Model button inside the app to pick a model file.

"""

# core GUI + image processing
import tkinter as tk
from tkinter import filedialog, messagebox

# Pillow for image creation/manipulation
from PIL import Image, ImageDraw, ImageOps,ImageTk

# numpy for array manipulation
import numpy as np

# attempt to import TensorFlow Keras loader; if not present, model-loading button
# will still be available but loading will fail with an informative message.
try:
    from  keras.models import load_model
except Exception:
    load_model = None

import os


class EMNISTApp:
    """Main application class.

    Responsibilities:
      - maintain a Tkinter Canvas that the user draws on
      - maintain a parallel PIL Image where strokes are recorded (this image is
        what we preprocess and feed to the CNN)
      - provide controls to load model, clear, save, predict, and tune tiny
        preprocessing toggles (invert / rotate / label shift)
    """

    def __init__(self, root):
        # store root (Tk) reference
        self.root = root
        # window title
        root.title('EMNIST handwriting GUI')

        # --- canvas size ---
        # choose a multiple of 28 for nice scaling when downsampling; here 280
        # gives a comfortably large drawing area while keeping preprocessing
        # straightforward.
        self.canvas_width = 280
        self.canvas_height = 280

        # pen thickness (in pixels on both Tk canvas and PIL draw)
        self.pen_width = 15

        # drawing colors: black background, white pen -- this matches many
        # MNIST/EMNIST preprocessing flows where strokes are non-zero (bright)
        self.bg_color = 'black'   # canvas background
        self.pen_color = 'white'  # drawing color

        # --- create Tkinter Canvas (visual) ---
        self.canvas = tk.Canvas(root,
                                width=self.canvas_width,
                                height=self.canvas_height,
                                bg=self.bg_color,
                                cursor='cross')
        self.canvas.grid(row=0, column=0, columnspan=6, padx=10, pady=10)

        # --- create a parallel PIL image (grayscale) that mirrors the canvas ---
        # mode 'L' for (8-bit) grayscale. Background is 0 (black).
        self.image = Image.new('L', (self.canvas_width, self.canvas_height), 0)
        # ImageDraw lets us draw the same strokes into the PIL image.
        self.draw = ImageDraw.Draw(self.image)

        # variables for mouse tracking
        self.last_x, self.last_y = None, None

        # bind mouse events: press, move-with-button, and release
        self.canvas.bind('<ButtonPress-1>', self.start_draw)
        self.canvas.bind('<B1-Motion>', self.draw_event)
        self.canvas.bind('<ButtonRelease-1>', self.end_draw)

        # --- control widgets ---
        # Predict button
        self.btn_predict = tk.Button(root, text='Predict', width=12, command=self.predict)
        self.btn_predict.grid(row=1, column=0, pady=6)

        # Clear button
        self.btn_clear = tk.Button(root, text='Clear', width=12, command=self.clear)
        self.btn_clear.grid(row=1, column=1, pady=6)

        # Save image button
        self.btn_save = tk.Button(root, text='Save Image', width=12, command=self.save_image)
        self.btn_save.grid(row=1, column=2, pady=6)

        # Load model button
        self.btn_load = tk.Button(root, text='Load Model', width=12, command=self.load_model_dialog)
        self.btn_load.grid(row=1, column=3, pady=6)

        # Live prediction toggle (predict after each stroke)
        self.live_var = tk.IntVar(value=0)
        self.chk_live = tk.Checkbutton(root, text='Live predict', variable=self.live_var, command=self._toggle_live)
        self.chk_live.grid(row=1, column=4)

        # Invert colors toggle: some models expect inverted input. Let user toggle.
        self.invert_var = tk.IntVar(value=0)
        self.chk_invert = tk.Checkbutton(root, text='Invert colors', variable=self.invert_var)
        self.chk_invert.grid(row=1, column=5)

        # Rotate toggle: some EMNIST conventions require rotation (90°). Let user
        # try both if predictions look wrong.
        self.rotate_var = tk.IntVar(value=0)
        self.chk_rotate = tk.Checkbutton(root, text='Rotate 90°', variable=self.rotate_var)
        self.chk_rotate.grid(row=2, column=5)

        # Label shift spinbox: if your model's labels are shifted (e.g. EMNIST
        # original labels sometimes start at 1) you can set 0 or 1. Default 0.
        tk.Label(root, text='Label shift').grid(row=2, column=0)
        self.shift_var = tk.IntVar(value=0)
        self.spin_shift = tk.Spinbox(root, from_=-2, to=2, width=5, textvariable=self.shift_var)
        self.spin_shift.grid(row=2, column=1)

        # Result display: predicted character and confidence
        self.result_label = tk.Label(root, text='Prediction: —', font=('Helvetica', 16))
        self.result_label.grid(row=2, column=2, columnspan=2)

        # Small preview of the 28x28 image the model sees (scaled up in UI)
        self.preview_label = tk.Label(root, text='Preview (28x28)')
        self.preview_label.grid(row=3, column=0, columnspan=2)
        # placeholder for preview as a Tk PhotoImage (set in update_preview)
        self.preview_photo = None
        self.preview_canvas = tk.Canvas(root, width=140, height=140, bg='white')
        self.preview_canvas.grid(row=3, column=2, columnspan=2)

        # status label for messages
        self.status_label = tk.Label(root, text='Model: not loaded', fg='red')
        self.status_label.grid(row=4, column=0, columnspan=6, pady=(6,0))

        # attempt to auto-load a default model file if it exists (convenience)
        default_path = 'alphabet_model.keras'
        self.model = None
        if os.path.exists(default_path) and load_model is not None:
            try:
                self.model = load_model(default_path)
                self.status_label.config(text=f'Loaded model: {default_path}', fg='green')
            except Exception as e:
                # if automatic load fails, leave model as None but inform user
                self.status_label.config(text=f'Auto-load failed: {e}', fg='orange')

    # ---------------- mouse drawing handlers ----------------
    def start_draw(self, event):
        """Record starting coordinates when mouse button pressed."""
        self.last_x, self.last_y = event.x, event.y

    def draw_event(self, event):
        """Draw both on the visible Tkinter Canvas and on the hidden PIL image.

        We draw a thick rounded line from (last_x,last_y) to (x,y) so strokes are
        continuous. Doing the same operation to the PIL image keeps the model's
        input consistent with what the user sees.
        """
        x, y = event.x, event.y
        if self.last_x is not None and self.last_y is not None:
            # draw on tk canvas (visual)
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                    fill=self.pen_color,
                                    width=self.pen_width,
                                    capstyle=tk.ROUND,
                                    smooth=True)

            # draw on PIL image (actual data for model)
            # Note: PIL coordinates align with canvas coordinates here.
            self.draw.line([self.last_x, self.last_y, x, y], fill=255, width=self.pen_width)

        # update last positions
        self.last_x, self.last_y = x, y

    def end_draw(self, event):
        """Reset last coords on mouse button release. If live predict is on,
        perform a prediction after the stroke finishes."""
        self.last_x, self.last_y = None, None
        if self.live_var.get():
            self.predict()

    # ---------------- control callbacks ----------------
    def clear(self):
        """Clear both canvas and PIL image."""
        self.canvas.delete('all')
        self.image = Image.new('L', (self.canvas_width, self.canvas_height), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text='Prediction: —')
        self.update_preview()

    def save_image(self):
        """Save the current high-resolution drawing (the PIL image) to disk."""
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG','*.png')])
        if not path:
            return
        # save current PIL image
        self.image.save(path)
        messagebox.showinfo('Saved', f'Saved drawing to: {path}')

    def load_model_dialog(self):
        """Open a file dialog and attempt to load a Keras model from the chosen file.

        If TensorFlow/Keras isn't installed or the file is not a Keras model, a
        helpful error message is shown.
        """
        if load_model is None:
            messagebox.showerror('Missing dependency', 'TensorFlow/Keras is not available in this Python environment. Install tensorflow and try again.')
            return

        path = filedialog.askopenfilename(filetypes=[('Keras model','*.h5 *.keras'), ('All files','*.*')])
        if not path:
            return
        try:
            self.model = load_model(path)
            self.status_label.config(text=f'Loaded model: {os.path.basename(path)}', fg='green')
            messagebox.showinfo('Loaded', f'Model loaded from: {path}')
        except Exception as e:
            messagebox.showerror('Load failed', f'Cannot load model: {e}')

    def _toggle_live(self):
        """Update status message when live predict toggled."""
        if self.live_var.get():
            self.status_label.config(text='Live prediction: ON', fg='blue')
        else:
            self.status_label.config(text='Live prediction: OFF', fg='black')

    # ---------------- preprocessing + predict ----------------
    def preprocess_for_model(self, pil_img):
        """Preprocess a PIL grayscale image (mode 'L') into a model-ready
        numpy array shaped (1,28,28,1) with values in [0,1].

        Steps implemented here:
          1. optional invert (user toggle)
          2. optional rotate 90° (user toggle)
          3. crop to bounding box of non-zero pixels
          4. resize the cropped image so the largest side == 20 px (keeps strokes)
          5. paste the resized image centered in a 28x28 black canvas
          6. normalize to [0,1] and add batch and channel dims

        This is the common MNIST-style preprocessing used by many models.
        """
        img = pil_img.copy()

        # optional invert
        if self.invert_var.get():
            # ImageOps.invert only works on 'L' or 'RGB' images
            img = ImageOps.invert(img)

        # optional rotate
        if self.rotate_var.get():
            img = img.rotate(90, expand=True)

        # crop to bbox of non-zero (non-background) pixels
        bbox = img.getbbox()
        if bbox is None:
            # nothing drawn
            return None
        img = img.crop(bbox)

        # scale so largest side is 20 pixels (typical MNIST centering approach)
        max_side = max(img.size)
        scale = 20.0 / max_side
        new_size = (max(1, int(round(img.size[0] * scale))),
                    max(1, int(round(img.size[1] * scale))))
        img = img.resize(new_size, Image.LANCZOS)

        # create 28x28 and paste centered
        new_img = Image.new('L', (28, 28), 0)
        upper_left = ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2)
        new_img.paste(img, upper_left)

        # normalize to [0,1] float32
        arr = np.array(new_img).astype('float32') / 255.0
        # add batch and channel dimensions expected by Keras conv models
        arr = arr.reshape(1, 28, 28, 1)
        return arr

    def predict(self):
        """Run the model on current drawing and update UI with top predictions.

        The prediction flow:
          - preprocess
          - call model.predict
          - compute top-3 and map indices to letters with optional label shift
        """
        if self.model is None:
            messagebox.showerror('No model', 'No model loaded. Place alphabet.keras next to this script or use Load Model button.')
            return

        arr = self.preprocess_for_model(self.image)
        if arr is None:
            messagebox.showinfo('Empty', 'No stroke detected. Draw something first.')
            return

        # update preview to show the 28x28 input we feed to the network
        self.update_preview(from_array=arr)

        # run prediction (Keras models expect numpy inputs)
        try:
            preds = self.model.predict(arr)
        except Exception as e:
            messagebox.showerror('Prediction error', f'Model failed during prediction: {e}')
            return

        # flatten to 1D probability vector
        preds = np.asarray(preds)
        if preds.ndim == 2:
            probs = preds[0]
        elif preds.ndim == 1:
            probs = preds
        else:
            messagebox.showerror('Unexpected model output', f'Model output shape {preds.shape} not supported')
            return

        # show top-3
        top3 = probs.argsort()[-3:][::-1]

        # label shift: sometimes EMNIST labels are 1..26 instead of 0..25
        shift = int(self.shift_var.get())

        def idx_to_letter(idx):
            mapped = idx + shift
            if mapped < 0 or mapped >= 26:
                return '?'
            return chr(ord('a') + mapped)

        top_text = ', '.join([f"{idx_to_letter(i)} ({probs[i]*100:.1f}%)" for i in top3])
        self.result_label.config(text=f'Prediction: {top_text}')

    # ---------------- preview helper ----------------
    def update_preview(self, from_array=None):
        """Render a scaled preview of the 28x28 input on the small preview canvas.

        If from_array is None we will preprocess the current image to show.
        """
        if from_array is None:
            arr = self.preprocess_for_model(self.image)
            if arr is None:
                # show blank preview
                self.preview_canvas.delete('all')
                return
            # arr shape (1,28,28,1)
            img28 = (arr[0, :, :, 0] * 255).astype(np.uint8)
            pil28 = Image.fromarray(img28, mode='L')
        else:
            # from_array expected shape (1,28,28,1)
            pil28 = Image.fromarray((from_array[0, :, :, 0] * 255).astype(np.uint8), mode='L')

        # scale up for display (x5 -> 140x140)
        preview = pil28.resize((140, 140), Image.NEAREST)
        # convert to PhotoImage for Tk
        self.preview_photo =ImageTk.PhotoImage(preview)
        # clear and draw the preview image
        self.preview_canvas.delete('all')
        self.preview_canvas.create_image(0, 0, anchor='nw', image=self.preview_photo)


# ---------------- run the app ----------------
if __name__ == '__main__':
    root = tk.Tk()
    app = EMNISTApp(root)
    root.mainloop()


# ---------------- Notes for PyTorch users ----------------
# If your trained model is PyTorch (a .pt/.pth file), you can adapt the
# `predict()` method by converting the 28x28 numpy array into a torch tensor and
# calling your model. Example (not in the GUI to avoid extra runtime deps):
#
# import torch
# model = torch.load('model.pth', map_location='cpu')
# model.eval()
# with torch.no_grad():
#     t = torch.from_numpy(arr).float()          # arr shape (1,28,28,1)
#     t = t.permute(0,3,1,2)   # to (1,1,28,28) if your model expects channels-first
#     out = model(t)
#     probs = torch.softmax(out, dim=1).cpu().numpy()[0]
#
# Ensure that channel ordering, normalization and expected input size match your
# training pipeline. If you used torchvision.transforms normalization during
# training (mean/std), apply the same transform here before feeding the tensor.
