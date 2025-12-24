# Real-Time Wallet Detection using YOLOv8

This project implements a real-time wallet detection system using YOLOv8 and transfer learning.

## Features
- Custom wallet detector fine-tuned from a COCO-pretrained YOLOv8 model
- Real-time webcam inference
- Combined detection of general objects and wallets

## Files
- detect_wallet_webcam.py – wallet-only detection
- detect_objects_and_wallet.py – object + wallet detection
- train_wallet_universe.py – training script

## Notes
- Datasets and trained model weights are excluded due to size.
- Paths are configured for local execution.
