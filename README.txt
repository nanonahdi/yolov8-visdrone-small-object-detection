AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model (VisDrone)
Student: <Your Name> | Roll No: <Your Roll No>
GitHub: <your repo link>

1. DATASET
   VisDrone2019-DET (aerial images; 10 classes: pedestrian, people, bicycle, car, van, truck,
   tricycle, awning-tricycle, bus, motor).  Source: https://github.com/VisDrone/VisDrone-Dataset
   (same data as the Kaggle copy). Downloaded automatically by Ultralytics ('VisDrone.yaml').
   Splits (full dataset, no subsampling): train 6471 | validation 548 | test (test-dev) 1610 images.
   The test split is NEVER used for training or model selection. Exact counts are printed in the
   notebook and stored in results/split_sizes.json.

2. PREPROCESSING
   - Ultralytics VisDrone script converts annotations to YOLO format (class, x_c, y_c, w, h normalised)
     and removes "ignored regions" (class 0). The 10 real classes become ids 0-9.
   - Images are letter-boxed/resized to 640 px by YOLOv8 for BOTH models (same resolution).
   - Training augmentations: Ultralytics defaults (mosaic, HSV, flip, scale, translate).
   - Fair comparison: the COCO baseline has 80 classes, so both models are scored in a shared 6-class space
     (person = pedestrian+people, bicycle, car = car+van, motorcycle, bus, truck). Tricycle classes excluded.

3. MODELS / TRAINING PARAMETERS (editable in notebook cell 1)
   Architecture yolov8s (COCO-pretrained). Baseline = pretrained weights without fine-tuning.
   Fine-tuned: epochs 30 (max, early stop patience 10), batch 16, imgsz 640, optimizer AdamW,
   lr0 0.001, lrf 0.01, weight decay 0.0005, seed 0, deterministic=True, AMP on.
   Best checkpoint chosen on the VALIDATION split (best.pt). Final used values are saved in
   results/training_config.yaml (Ultralytics args.yaml) and results/results.json.

4. EVALUATION
   Same test images, same imgsz, same evaluator for both models (own COCO-style evaluator, 101-point AP).
   Precision/Recall: macro average over classes at conf 0.25, IoU 0.5. mAP@0.5 and mAP@0.5:0.95 from conf >= 0.001.
   Inference time = pre-process + inference + NMS per image, batch size 1, 200 test images, after warm-up. FPS = 1000/ms.
   Extra analysis: recall by object size (COCO small/medium/large), crowded (>= 50 objects) vs sparse images, false positives.

5. EXECUTION ENVIRONMENT
   Google Colab, Python 3.x, NVIDIA T4 GPU. Exact versions are written by the notebook to
   results/environment.json and results/requirements_frozen.txt. Random seed: 0.

6. REQUIRED LIBRARIES
   ultralytics, torch, torchvision, opencv-python, numpy, pandas, matplotlib, python-docx, pillow (see requirements.txt)

7. HOW TO REPRODUCE
   a) Open YOLOv8_VisDrone_Assignment2.ipynb in Google Colab, Runtime > Change runtime type > T4 GPU.
   b) Fill STUDENT_NAME / ROLL_NO / GITHUB_URL in cell 1 (optional: MOUNT_DRIVE=True to keep checkpoints).
   c) Runtime > Run all. It downloads the data, evaluates the baseline, fine-tunes, evaluates the
      fine-tuned model, draws all figures, and writes Technical_Report.docx.
      If Colab disconnects during training: set TRAIN_MODE="resume" (needs MOUNT_DRIVE=True) and run again.
   d) Real-time demo on a laptop with a webcam:
         pip install ultralytics opencv-python
         python demo_realtime.py --weights best.pt --source 0 --save demo.mp4
      (shows boxes, class labels, confidence and FPS; saves the real annotated output, 15-20 s)
   e) Save the notebook WITH outputs and upload everything to GitHub.

8. FILES
   YOLOv8_VisDrone_Assignment2.ipynb  full code (keep outputs)    best.pt  fine-tuned weights (created by notebook)
   demo_realtime.py                   real-time demo script        demo.mp4 demo video (recorded by you)
   results/                           tables, figures, samples, training log/config, results.json
   Technical_Report.docx              generated report (5 pages)   requirements.txt, README.txt
