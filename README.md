# LungCare Pi Camera

**An offline, low-cost screening prototype on Raspberry Pi 4 that segments suspected abnormal regions on CT films and on-screen scans captured by camera, with no GPU or internet connection required.**

Point the camera at a CT slice on film or a screen, and LungCare Pi Camera photographs it, runs a 2D segmentation model on the Pi's CPU, and saves a mask overlay with the position of each suspected region. It can repeat this automatically, one image after another, until stopped. It also reads existing image and DICOM files.

> **Research and education only.** This is not a medical device and has not been clinically validated. A marked region is not a diagnosis, and an empty mask does not rule out disease.

## Contents

- [1. Features](#1-features)
- [2. How it works](#2-how-it-works)
- [3. Hardware](#3-hardware)
- [4. Installation](#4-installation)
- [5. Preparing a model](#5-preparing-a-model)
- [6. Configuration](#6-configuration)
- [7. Processing image files](#7-processing-image-files)
- [8. Using the camera](#8-using-the-camera)
- [9. Output](#9-output)
- [10. Design choices](#10-design-choices)
- [11. Testing](#11-testing)
- [12. Project structure](#12-project-structure)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Privacy](#14-privacy)
- [15. Limitations](#15-limitations)
- [16. Roadmap](#16-roadmap)
- [17. Related project](#17-related-project)
- [18. References](#18-references)
- [19. Author](#19-author)

## 1. Features

- **Runs offline:** after setup, images are processed on the device, with no internet connection or cloud service.
- **Multi-threaded CPU inference:** runs TorchScript and ONNX models without a GPU, with a configurable number of threads.
- **Automated repeated capture:** photographs and analyzes one CT image after another at a chosen interval.
- **Mask overlays:** marks each suspected region in red on the original image.
- **Three image sources:** camera captures, PNG/JPEG/BMP files, and CT DICOM slices.
- **Region of interest:** limits analysis to the CT slice and ignores borders, text, and toolbars.
- **Located results:** reports a bounding box and area for every connected region.
- **Repeatable output:** records the settings plus a fingerprint of the model and image for each run.
- **Safe input handling:** rejects unsupported DICOM files and invalid model output instead of guessing.

## 2. How it works

```text
Camera capture          PNG / JPEG / BMP          CT DICOM slice
      |                        |                         |
      +-----------+------------+               Convert to HU and
                  |                            apply CT window
                  |                                      |
                  +------------------+-------------------+
                                     |
                         Crop to region of interest
                                     |
                          Resize and normalize
                                     |
                        2D segmentation model (CPU)
                                     |
                      Pixel scores -> threshold -> mask
                                     |
                       Find connected 2D regions
                                     |
                 Overlay, mask, scores, and JSON report
```

### Technology stack

| Component | Technology | Role |
| --- | --- | --- |
| Device | Raspberry Pi 4, 64-bit OS | Capture, inference, and storage |
| Image processing | OpenCV, NumPy | Decoding, cropping, resizing, overlays, and region analysis |
| Medical imaging | pydicom | DICOM reading and Hounsfield unit conversion |
| Inference | PyTorch TorchScript or ONNX Runtime | CPU execution of the segmentation model |
| Camera interface | External command through `subprocess` | Works with different camera drivers |

### Data shapes

The table follows one camera image through the pipeline with the example configuration:

| Stage | Data type | Shape |
| --- | --- | --- |
| Loaded image | `float32`, 0 to 1 | `[H, W, 3]` |
| Cropped region | `float32`, 0 to 1 | `[h, w, 3]` |
| Model input | `float32`, normalized | `[1, 1, 256, 256]` |
| Model output | Logits | `[1, 1, 256, 256]` for a full-resolution model |
| Restored scores | `float32`, 0 to 1 | `[H, W]` |
| Final mask | `uint8`, 0 or 1 | `[H, W]` |

Here, `H x W` is the original image size and `h x w` is the size of the region of interest. Because scores return to the original coordinates, every mask and bounding box lines up with the source image.

### Processing steps in detail

1. **Load.** Photos must be readable 8-bit grayscale or three-channel images. Images with an alpha channel are rejected rather than converted silently. DICOM pixels are converted to Hounsfield units (HU).
2. **Crop.** The region of interest is cut from the full-resolution image before resizing, so the slice uses as much of the model input as possible.
3. **Resize.** The crop is stretched to the model's input size with bilinear interpolation. Aspect ratio is not preserved.
4. **Normalize.** Pixels are scaled to 0-1, then transformed with `(pixel - mean) / std` for each channel. Three-channel input uses RGB order.
5. **Infer.** The model receives one `float32` tensor in `[1, C, H, W]` order.
6. **Decode.** Logits pass through a sigmoid. Probability output is checked to be between 0 and 1. NaN or infinite values stop the run.
7. **Restore.** Scores are resized back to the crop and placed in their original position. Everything outside the region of interest is set to 0.
8. **Threshold.** Pixels with a score equal to or above `threshold` form the mask. DICOM padding pixels are always excluded.
9. **Locate.** Connected pixels, including diagonal neighbors, are grouped into regions. Each region gets a bounding box and an area.

### DICOM conversion

```text
HU    = stored_pixel x RescaleSlope + RescaleIntercept
low   = window_center - window_width / 2
value = clip((HU - low) / window_width, 0, 1)
```

With the example center of -600 and width of 1500, the window covers -1350 to 150 HU. This is a sample setting, not a standard for every model.

### Execution and threading

Images are processed one at a time. In repeated camera mode, each cycle runs in this order:

```text
capture -> load -> crop and normalize -> infer -> save results -> wait -> next capture
```

The model is loaded once at startup and reused, so later images avoid the loading cost. Parallel work happens inside the model runtime, where the `threads` setting controls how many CPU threads share each operation:

| Runtime | Setting |
| --- | --- |
| TorchScript | `torch.set_num_threads(threads)` |
| ONNX Runtime | `intra_op_num_threads = threads`, `inter_op_num_threads = 1` |

Processing in sequence keeps only one image in the pipeline at a time and ensures that each result belongs to the image just captured. It also means the prototype does not provide a live video preview.

## 3. Hardware

| Part | Notes |
| --- | --- |
| Raspberry Pi 4 | 64-bit Raspberry Pi OS |
| Camera | OV-series module, such as OV5642, with a working capture command |
| CT source | Film on a lightbox, or a CT slice on a screen |
| Stand or mount | Keeps the camera steady and parallel to the image |

A camera is optional. The program can also process existing files, including on an ordinary computer.

### Camera connection

"OV5642" names the image sensor, not the whole board. Modules with the same sensor can use different connections:

- An **ArduCAM Mini OV5642** usually needs SPI for image data and I2C for sensor settings.
- Other OV5642 boards may use a different interface.

Check the schematic of the exact board before wiring it, especially the voltage and the chip-select (CS) pin. A bare DVP OV5642 is not an SPI camera.

Camera drivers and OV5642 register tables are not included in this repository. The older ArduCAM examples listed in the references target BCM2835/2836 boards and may not run unchanged on a Raspberry Pi 4 or a current version of Raspberry Pi OS. `cv2.VideoCapture(0)` should not be expected to read an SPI camera.

### What the camera can and cannot capture

The camera records visible light from film or a screen. It does not perform a CT scan. A photograph has no reliable HU values or millimeter scale, so the original DICOM file is always the better input when it is available.

## 4. Installation

Use **Python 3.11, 3.12, or 3.13**.

### 1. Clone the repository

```bash
git clone https://github.com/Dpt1012/LungCare-Pi-Camera.git
cd LungCare-Pi-Camera
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the packages

```bash
pip install -r requirements.txt
```

### 4. Install one model runtime

For TorchScript:

```bash
pip install "torch==2.13.0"
```

For ONNX:

```bash
pip install onnxruntime
```

Newer PyTorch releases have removed `torch.jit.script`, which the export tool and tests use, so the version above is pinned. Python 3.11 is the minimum because the program uses `hashlib.file_digest`.

Packages on the Pi must match both the Python version and Linux ARM64. Packages built for x86 computers will not work.

### Memory and speed

- Start with 256 x 256 only if the model was trained at that size.
- Start with `threads: 2`, then measure other values on the device.
- Process one slice at a time to limit memory use.
- Reducing the image size is faster, but it can erase small nodules.

No frame rate is promised. Time depends on the model, its input size, and the temperature of the Pi.

## 5. Preparing a model

**No trained model is included in this repository.** You need weights trained for lung nodule or tumor segmentation, together with their architecture and preprocessing settings.

### Model requirements

| | Requirement |
| --- | --- |
| Input | `float32` tensor, shape `[1, C, H, W]`, where C is 1 or 3 |
| Output | One tensor, shape `[1, 1, h, w]` |
| Output class | Suspected lesion or nodule |
| Output values | Logits or probabilities |

Classification, YOLO, 3D, and multi-class models are not supported directly. A model that segments the whole lung will not find nodules.

### Option A: use the LungCare FPN EfficientNet-B4 model

[AI LungCare](https://github.com/Dpt1012/LungApp-Project) uses an FPN model with an EfficientNet-B4 encoder. This encoder cannot be exported with `export_pt.py`, so it is traced instead.

Install the matching packages:

```bash
pip install "segmentation-models-pytorch==0.3.3" "timm==0.9.2" "torchvision==0.28.0"
```

Save this as `trace_model.py`:

```python
import torch
import segmentation_models_pytorch as smp

# Only load a checkpoint that you trust.
checkpoint = torch.load(
    "fpn_efficientnet_b4_gpu_p100_optimized_best.pt",
    map_location="cpu",
    weights_only=False,
)
state = checkpoint.get("model_state_dict", checkpoint)

model = smp.FPN(
    "efficientnet-b4", encoder_weights=None, in_channels=1, classes=1
)
model.load_state_dict(state)
model.encoder.set_swish(memory_efficient=False)
model.eval()

with torch.inference_mode():
    traced = torch.jit.trace(model, torch.zeros(1, 1, 256, 256))

traced.save("model_scripted.pt")
```

Run it:

```bash
python trace_model.py
```

This model has about 19.4 million parameters, so its weights alone need roughly 77 MB in `float32`. Memory use during inference is higher.

Then set `"mean": [0.5]` and `"std": [0.5]` in `config.json`, and keep the size at 256 x 256.

### Option B: export another PyTorch model

`export_pt.py` converts a checkpoint to TorchScript when the architecture supports scripting:

```bash
python export_pt.py \
  --checkpoint best.pt \
  --factory my_network:UNet \
  --kwargs '{"in_channels":1,"out_channels":1}' \
  --config config.json \
  --out model_scripted.pt
```

`my_network:UNet` is an example. Replace it with the module and class used in training. Its module must be in the current folder or on the Python path.

The export tool:

- accepts a plain state dictionary, or one stored under `state_dict` or `model_state_dict`
- loads weights strictly, so missing or unexpected layers cause an error
- refuses to open a whole pickled model
- converts the model with `torch.jit.script`
- compares the original and exported models on two inputs before saving

Checkpoints whose layer names start with `module.` need that prefix removed first. The architecture is never guessed from the weights file. Use the same code and library versions as in training.

### Option C: use ONNX

Provide an ONNX model that meets the requirements above and set `"engine": "onnx"`.

## 6. Configuration

Create your configuration from the example:

```bash
cp config.example.json config.json
```

| Setting | Example | Meaning |
| --- | --- | --- |
| `engine` | `torchscript` | `torchscript` or `onnx` |
| `source_kind` | `photo` | `photo` for 8-bit images and the camera, or `dicom` |
| `height`, `width` | `256`, `256` | Model input size |
| `channels` | `1` | 1 for grayscale or 3 for RGB |
| `resize` | `stretch` | The only supported resize method |
| `mean`, `std` | `[0.0]`, `[1.0]` | Normalization, with one value per channel |
| `output_kind` | `logits` | `logits` or `probabilities` |
| `threshold` | `0.5` | Minimum pixel score included in the mask |
| `window_center` | `-600` | Center of the CT window, for DICOM only |
| `window_width` | `1500` | Width of the CT window, for DICOM only |
| `threads` | `2` | CPU threads used for inference |

These settings must match the model's training setup. A wrong normalization or CT window can produce a believable but meaningless mask. Choose the threshold using validation data.

If training used letterboxing, z-score normalization, CLAHE, or another CT window, change the preprocessing code to match before trusting any result.

## 7. Processing image files

### One image

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results batch ct_slice.png
```

### A folder

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results batch input_images
```

### Only part of the image

Give the region as `X Y WIDTH HEIGHT`, in pixels of the original image:

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results --roi 100 80 600 600 batch input_images
```

### DICOM slices

Set `"source_kind": "dicom"` in `config.json`, then run:

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results batch input_dicom
```

Use a folder that contains only the series to process. The output folder must be outside the input folder.

**Accepted:** single-frame, monochrome CT DICOM files with a linear rescale to Hounsfield units.
**Rejected:** localizers, multi-frame files, non-CT images, and files without rescale values.

More details:

- DICOM folders are read recursively, including files without an extension.
- Compressed files may need an additional pydicom decoder. A reading error is reported as a failure, never as "no region found".
- Slices are not filtered by orientation. Use the same plane as in training.
- Slices are not sorted by position or combined into a 3D volume.
- Padding pixels are removed from the mask.
- `MONOCHROME1` display inversion is ignored because the program works with HU values.

## 8. Using the camera

### 1. Create a capture command

The program works with any camera that has a command which takes one picture, saves it as a JPEG, and exits. Put that command in `capture_command.json`, with `{output}` where the file path belongs.

For a camera supported by `rpicam-apps`:

```json
["rpicam-still", "-n", "-o", "{output}"]
```

For a module with its own driver:

```json
["/home/pi/ov5642_driver/capture_one", "--output", "{output}"]
```

The second path is an example. Replace it with the real command for your module, and test the command on its own first.

The command must:

- contain `{output}`, which the program replaces with a temporary file path
- write one complete JPEG to that path, then exit with code 0
- finish before the timeout

It runs without a shell, so pipes, redirection, and `~` do not work. Do not use `sudo` or a command that opens a window. The user running the program needs permission to use SPI and I2C if the module requires them. If a driver can only stream video, write a small wrapper that saves one frame and exits.

### 2. Capture one image

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results capture --command-json capture_command.json
```

### 3. Capture repeatedly

```bash
python segment.py --model model_scripted.pt --config config.json \
  --out results --roi 100 80 600 600 \
  capture --command-json capture_command.json --count 0 --interval 3
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--count` | `1` | Number of images, or `0` to continue until Ctrl+C |
| `--interval` | `2` | Seconds to wait after each image is processed |
| `--timeout` | `30` | Maximum seconds allowed for each capture |

The interval starts after capture and analysis finish, so it is not a frame rate. Change the CT slice before the next capture. The program does not move film or change slices on a screen.

### Taking a usable picture

- For a film sheet with several panels, crop each panel or run each one with its own region of interest.
- Show one CT slice at a time.
- Keep the camera parallel to the film or screen.
- Avoid reflections, shadows, and blur.
- Keep text, rulers, and window borders outside the region of interest.
- Use the original DICOM file when it is available.

## 9. Output

Each image gets its own folder, named by the SHA-256 fingerprint of its content:

```text
results/
├── 793feb5c11c6.../
│   ├── overlay.png     Original image with the predicted region in red
│   ├── mask.png        Black background, white predicted region
│   ├── score.npy       Model score for every pixel
│   └── result.json     Settings, regions, and processing time
└── batch_status.json   Summary of successful and failed files (batch mode)
```

Shortened example of `result.json`:

```json
{
  "status": "inference_completed",
  "diagnosis": null,
  "roi_xywh": [100, 80, 600, 600],
  "region_count_2d": 1,
  "regions": [
    {
      "bbox_xywh_px": [312, 245, 38, 34],
      "area_px": 870
    }
  ],
  "processing_seconds": 4.2
}
```

The numbers above only show the format. They are not a measured result.

- `bbox_xywh_px` is the left edge, top edge, width, and height of a region.
- `area_mm2` is added for DICOM files that include pixel spacing.
- `region_count_2d` counts separate areas on one slice. It is not a tumor count.
- Scores are model outputs, not the probability of cancer.

### File details

| File | Format |
| --- | --- |
| `overlay.png` | Full-size image, with the region blended in red and a "Research only" label |
| `mask.png` | Full-size 8-bit image, where 0 is background and 255 is a predicted region |
| `score.npy` | Full-size `float32` array of scores from 0 to 1 |
| `result.json` | Settings, model and image fingerprints, region of interest, regions, pixel spacing, and processing time |
| `batch_status.json` | Number of files, number of failures, and each error message |

`processing_seconds` covers inference, region analysis, and saving the images. It does not include camera capture, image loading, or model loading.

In batch mode, one failed file does not stop the others. The program returns exit code 1 if any file failed and 0 if all succeeded. A successful run with an empty mask is not a failure.

Processing the same image again overwrites its earlier result. Use a new output folder when changing the model or settings.

## 10. Design choices

**Local processing.** Medical images stay on the device, and the prototype can work without an internet connection after setup.

**Separate camera command.** OV-series boards use different drivers. Calling an external command keeps the analysis code independent of one board.

**Explicit model settings.** Preprocessing is never guessed from the model file, because an incorrect guess could silently change the result.

**No hidden size filter.** Small regions are kept, so a small nodule is not removed without notice. This can increase false positives.

**Visible failures.** A failed file is reported separately from a successful run that found no region.

## 11. Testing

```bash
cd LungCare_Pi_Camera
python -m unittest discover -s tests -v
```

The four tests cover:

- TorchScript inference, region-of-interest alignment, and the JSON report
- Sigmoid conversion and rejection of invalid model output
- Checkpoint export and the camera capture command, using a simulated camera
- DICOM conversion, pixel padding, and rejection of multi-frame files

The tests use synthetic data. They check the software, not its ability to detect disease.

### Evaluating a real model

Before any use beyond experimentation, test the full system on patients who were not used in training:

| Measure | Question it answers |
| --- | --- |
| Dice and IoU | How closely does the mask match the expert outline? |
| Sensitivity per lesion | How many real lesions were found? |
| False positives per scan | How many healthy areas were marked? |
| Camera vs. original DICOM | How much accuracy is lost by photographing the slice? |
| Time and peak memory on a Pi | Is the model practical on this device? |

Results should be compared with radiologists' annotations.

## 12. Project structure

```text
LungCare-Pi-Camera/
├── segment.py              Image loading, inference, camera mode, and output
├── export_pt.py            Converts a PyTorch checkpoint to TorchScript
├── config.example.json     Example settings
├── requirements.txt        Packages, excluding the model runtime
└── LungCare_Pi_Camera/     Packaged copy of the project, including tests
    └── tests/
        └── test_pipeline.py
```

## 13. Troubleshooting

| Problem | What to do |
| --- | --- |
| `module 'torch.jit' has no attribute 'script'` | Run `pip install "torch==2.13.0"` |
| No package is available for the Pi | Use 64-bit Raspberry Pi OS and Python 3.11 to 3.13 |
| `Expected binary segmentation [1,1,H,W]` | The model has the wrong output. Use a single-class segmentation model |
| `Probability output outside [0,1]` | Set `"output_kind": "logits"` |
| `ROI lies outside image` | Check the coordinates against the original image size |
| `Camera command did not produce a JPEG` | Run the capture command by itself and check the path |
| The whole image is marked | Check `mean`, `std`, `output_kind`, and the region of interest |
| Processing is slow or runs out of memory | Use a smaller model and close other programs |

## 14. Privacy

- Images are not uploaded.
- Temporary camera pictures are deleted after processing. The overlay, mask, scores, and report are kept.
- Patient names printed on film or shown on a screen can still appear in the overlay. Remove or cover them before capture.
- Original files are not changed.
- Output folders use content fingerprints instead of source filenames, which can contain patient names. This is not full de-identification.

## 15. Limitations

- A photograph of a CT slice has lower quality than the original scan and no reliable Hounsfield units or physical scale.
- Models trained on original CT data may perform poorly on photographs because of glare, angle, brightness, and focus.
- Slices are processed separately. The program does not rebuild a 3D scan or match one lesion across slices.
- Region-of-interest coordinates are entered by hand, and perspective is not corrected.
- Inference can be slow on a Raspberry Pi 4, depending on the model.
- Accuracy, speed, and memory use have not yet been reported for this repository.

## 16. Roadmap

- Measure Dice, sensitivity, and false positives on held-out patients
- Measure inference time and memory use on a Raspberry Pi 4
- Train or fine-tune with CT images captured by the camera
- Test lighter models for faster inference
- Detect the CT slice area automatically

## 17. Related project

[AI LungCare](https://github.com/Dpt1012/LungApp-Project) is a desktop app for symptom screening and lung CT segmentation.

## 18. References

- [ArduCAM SPI camera examples](https://github.com/ArduCAM/RaspberryPi/tree/master/SPI_Camera)
- [pydicom: working with pixel data](https://pydicom.github.io/pydicom/stable/guides/user/working_with_pixel_data.html)
- [ONNX Runtime for Python](https://onnxruntime.ai/docs/get-started/with-python)
- [TorchScript documentation](https://docs.pytorch.org/docs/stable/jit.html)
- [American Cancer Society: lung nodules](https://www.cancer.org/cancer/types/lung-cancer/detection-diagnosis-staging/lung-nodules.html)

## 19. Author

**Phung Tan Dat**
Hanoi-Amsterdam High School for the Gifted, Vietnam
[phungtandat.com](https://www.phungtandat.com/)
