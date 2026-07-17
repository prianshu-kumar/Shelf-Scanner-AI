# 📚 Shelf Scanner AI

> An AI-powered computer vision system that detects books from bookshelf images, extracts book titles using OCR, and lays the foundation for an intelligent book discovery and recommendation platform.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-OCR-orange)
![Status](https://img.shields.io/badge/Status-Under%20Development-yellow)

---

# 📖 Overview

Shelf Scanner AI automates book identification from bookshelf images using modern computer vision techniques. The system detects individual book spines using YOLOv8, extracts book titles with OCR, and is designed to support intelligent book search and personalized recommendation systems.

The project demonstrates an end-to-end AI pipeline combining object detection, image preprocessing, OCR, and text processing.

---

# 🎯 Problem Statement

Identifying books from bookshelf images is challenging because of:

- Densely packed and overlapping books
- Vertical and rotated book titles
- Different lighting conditions
- Small and partially visible book spines
- Stylized fonts and complex cover designs

Traditional contour-based computer vision techniques struggle to separate adjacent books reliably, making them unsuitable for real-world bookshelf analysis.

---

# 💡 Solution

Shelf Scanner AI replaces traditional image processing with a deep learning-based perception pipeline.

The workflow consists of:

1. Detect books using **YOLOv8**
2. Crop individual book spines
3. Enhance image quality for OCR
4. Extract book titles using PaddleOCR
5. Clean OCR output for downstream processing
6. Prepare structured data for future recommendation systems

---

# 🚀 Features

- 📚 Book spine detection using YOLOv8
- 🔍 OCR-based book title extraction
- 🖼 Image preprocessing for improved text recognition
- 📐 Automatic bounding box generation
- 🧹 OCR text cleaning and normalization
- 🏗 Modular pipeline for future AI extensions

---

# 🛠 Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Object Detection | YOLOv8 (Ultralytics) |
| Computer Vision | OpenCV |
| OCR | PaddleOCR |
| Numerical Computing | NumPy |
| Future Integration | Sentence Transformers, Streamlit |

---

# 🏗 System Architecture

```
                Bookshelf Image
                       │
                       ▼
             YOLOv8 Book Detection
                       │
                       ▼
            Individual Book Crops
                       │
                       ▼
          Image Preprocessing
                       │
                       ▼
                PaddleOCR
                       │
                       ▼
             Text Cleaning
                       │
                       ▼
      Structured Book Metadata
                       │
                       ▼
     Recommendation Engine (Future)
```

---

# 📂 Project Structure

```
Shelf-Scanner-AI
│
├── Training Improvements
├── main.py
├── images.png
├── yolov8n.pt
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Shelf-Scanner-AI.git

cd Shelf-Scanner-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶ Usage

Run the application:

```bash
python main.py
```

The pipeline will:

- Load the bookshelf image
- Detect books using YOLOv8
- Extract titles using PaddleOCR
- Display annotated detections
- Print detected titles in the terminal

---

# 📊 Current Pipeline

```
Bookshelf Image
        │
        ▼
YOLOv8 Object Detection
        │
        ▼
Book Cropping
        │
        ▼
Image Enhancement
        │
        ▼
PaddleOCR
        │
        ▼
Text Cleaning
        │
        ▼
Detected Book Titles
```

---

# 📈 Sample Results

### Input

- Bookshelf image containing multiple books

### Output

- Bounding boxes around detected books
- OCR-extracted book titles
- Annotated output image

Example:

```
Detected Books

1. Atomic Habits
2. Deep Work
3. The Hobbit
4. Rich Dad Poor Dad
```

> *(Replace this section with screenshots after uploading your results.)*

---

# 📌 Future Improvements

- [ ] Fine-tune YOLOv8 on a custom bookshelf dataset
- [ ] Improve OCR performance for dense and stylized book spines
- [ ] Book title normalization using fuzzy matching
- [ ] Semantic search using text embeddings
- [ ] Personalized recommendation engine
- [ ] Streamlit web application
- [ ] Cloud deployment
- [ ] Mobile image support

---

# 🎓 Learning Outcomes

Through this project, I explored:

- Deep Learning-based Object Detection
- Computer Vision Pipelines
- OCR Integration
- Image Preprocessing Techniques
- AI Pipeline Engineering
- Modular ML System Design

---

# 📜 License

This project is released under the MIT License.

---

# 👤 Author

**Prianshu Kumar**

LinkedIn: www.linkedin.com/in/prianshu-kumar
