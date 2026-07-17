# Shelf Scanner AI

## Overview
A computer vision application that detects books from bookshelf images using YOLOv8 and extracts book titles using OCR.

## Features
- Book detection with YOLOv8
- OCR-based title extraction
- Image preprocessing
- Modular pipeline
- Ready for recommendation engine

## Tech Stack
- Python
- YOLOv8
- OpenCV
- PaddleOCR
- NumPy

## Pipeline
Image
↓
YOLO Detection
↓
Book Cropping
↓
OCR
↓
Text Cleaning

## Installation

pip install -r requirements.txt

## Run

python main.py