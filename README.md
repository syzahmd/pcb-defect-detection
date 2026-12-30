# PCB Defect Detection with Deep Learning (Object Detection)

Individual assignment, Artificial Intelligence (IMJ41203): Deep Learning for Real-World Applications.
Related to my FYP: *Edge-AI Industrial Inspector: Real-Time PCB Defect Detection System*.

**Live dashboard:** [PASTE STREAMLIT LINK HERE]

## 1. Problem and objectives
Manual PCB inspection is slow and inconsistent, and small defects are easily missed. This project
compares three deep learning object detectors that find and classify 6 PCB defect types, and selects
the model with the best accuracy and speed trade-off for edge deployment.

1. Prepare and analyse a public PCB defect dataset.
2. Train and compare three detectors on the same data split.
3. Evaluate with precision, recall, F1, mAP@0.5, mAP@0.5:0.95, speed and model size.
4. Select and justify the most suitable model.
5. Deploy an interactive dashboard for real-time inference.

## 2. Dataset
- **Name:** PKU-Market-PCB (6 defect classes: missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper)
- **Original source:** Open Lab on Human-Robot Interaction, Peking University
- **Original URL:** https://robotics.pkusz.edu.cn/resources/datasetENG
- **Paper:** Huang, W. and Wei, P., "A PCB Dataset for Defects Detection and Classification", arXiv:1901.08204, 2019
- **Copy used (YOLO format):** https://www.modelscope.ai/datasets/KeenForgeAI/PKU-Market-PCB-corrected
- **Licence:** the original authors state no licence (copyright status undetermined); used for academic purposes only
  with citation. The format conversion of the copy used is released under CC BY 4.0.
- **Size:** 693 images, 2,953 labelled defects. The data is synthetic (10 template boards with generated defects).

**Split (seed 42):** train 433 images / 1,740 boxes, validation 108 / 445, test 152 / 768.
The test set uses boards 10, 11 and 12, which never appear in training. No image appears in two splits.

**Download:** `pip install modelscope` then
`modelscope download --dataset KeenForgeAI/PKU-Market-PCB-corrected --local_dir PCB_data`.
Then run the notebook, which rebuilds the split.

## 3. Models (same split and settings: 50 epochs, 640 px, seed 0)
| Model | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | CPU ms/image | Size (MB) | Params (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 0.740 | 0.702 | 0.72 | 0.784 | 0.369 | 278 | 6.5 | 3.1 |
| **YOLOv8s (selected)** | 0.828 | 0.800 | 0.81 | 0.848 | 0.386 | 716 | 22.5 | 11.1 |
| RT-DETR-L | 0.912 | 0.888 | 0.90 | 0.918 | 0.406 | 2606 | 66.2 | 32.8 |

All metrics are on the unseen test set. GPU (Tesla T4) inference: YOLOv8n 6.0 ms, YOLOv8s 9.9 ms per image.
**Why YOLOv8s:** it meets the mAP@0.5 target (>0.80) while staying light enough for edge devices. RT-DETR-L is the
most accurate but about 3.6x slower on CPU and 66 MB. YOLOv8n is the fastest but misses about 30% of defects.
Best F1 of YOLOv8s on the test set is 0.81 at confidence 0.565, so the dashboard default is 0.55.

## 4. Repository contents
| File | Description |
|---|---|
| `PCB_Defect_Detection_Clean.ipynb` | Full pipeline: data, split, training, evaluation, benchmark |
| `app.py` | Streamlit dashboard source code |
| `requirements.txt` | Python libraries |
| `packages.txt` | Linux system dependencies required by OpenCV |
| `best_pcb_yolo.pt` | Trained YOLOv8s weights (selected model) |
| `samples/` | Test-set images for trying the dashboard |

The weights of the other two models are in the notebook's output folder (Google Drive) and can be retrained with the notebook.

## 5. Run the dashboard locally
```
pip install -r requirements.txt
streamlit run app.py
```

## 6. Dashboard features
Upload images, adjust confidence and IoU thresholds, view original and annotated images, detections with confidence,
defect counts per category, bounding-box coordinates, and download the annotated image, CSV results and a PDF report.

## 7. Limitations
Small objects (defects are about 2% of image width), synthetic data from only 10 board designs, and a 3-board test set.
Edge-device deployment (Jetson / Raspberry Pi) is part of the FYP and is not evaluated here.

## 8. Acknowledgements
PKU-Market-PCB dataset (Peking University), Ultralytics YOLOv8 and RT-DETR, Streamlit, Google Colab.
