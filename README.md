# Vehicle Detection with YOLOv3 (MATLAB)

Detects and segments vehicles (cars, buses and trucks) in a live or recorded video using the YOLOv3 network in MATLAB.

## How it works

1. Loads the YOLOv3 network from `yolov3.cfg` and `yolov3.weights`.
2. Reads the video frame by frame.
3. Crops a region of interest (ROI) from each frame.
4. Runs YOLOv3 on the ROI and keeps only the `car`, `bus` and `truck` detections.
5. Segments each detected vehicle (grayscale, binarize, mask) and puts it back in the frame.
6. Shows the processed frame.

## Requirements

- MATLAB R2021a or later
- Deep Learning Toolbox
- Computer Vision Toolbox

## Setup

1. Download `yolov3.cfg` and `yolov3.weights` from the [official YOLO page](https://pjreddie.com/darknet/yolo/).
2. Put both files in the same folder as `AHMED_217380_Vehicle_Detection.m`.
3. Put your video in the same folder, or set `video_file_path` at the top of the script (default: `Case1.wmv`).
4. Change `roi = [x y width height]` if you want a different region of the frame.
5. Run `AHMED_217380_Vehicle_Detection.m`.

## Files

| File | What it is |
| --- | --- |
| `AHMED_217380_Vehicle_Detection.m` | The detection and segmentation script |
| `AHMED217380.docx` | Project report with a full explanation of the code |
| `LICENSE` | Unlicense |

## Notes

The weights file and the video are large and are not stored in this repository.

## Author

Ahmed Ramie
