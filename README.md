🕵️ AI Fake Image Detector v2.0
Real-time Deepfake & Synthetic Image Detection using ResNet50 and Digital Forensics
📌 Project Overview
This project is a hybrid verification tool designed to distinguish between real human faces and AI-generated synthetic images (Deepfakes). Unlike standard classifiers, this system employs a Hybrid Analysis approach:

Computer Vision: A fine-tuned ResNet50 neural network detects microscopic pixel-level artifacts characteristic of diffusion models (Stable Diffusion, Midjourney).

Digital Forensics: An integrated EXIF Metadata Scanner extracts hardware signatures (Camera Make/Model, Software, Timestamps) to provide secondary verification of authenticity.

🚀 Key Features
Hybrid Analysis: Combines Deep Learning (PyTorch) with metadata forensics (Pillow).

High Performance: Achieved 98.97% Accuracy on a balanced validation set of 18,000+ images.

Real-time Dashboard: A clean, responsive Flask web interface with drag-and-drop support.

GPU Optimized: Specifically configured for the NVIDIA RTX 50-series (Blackwell) architecture.

🧪 Case Study: Overcoming "Domain Shift"
During development, the model initially struggled with professional celebrity portraits (High-Quality Real images), often flagging them as AI.

The Cause: The training set (LFW) consisted mostly of lower-quality, grainy images. The model incorrectly associated "high technical quality" with "AI-generated."

The Fix: Implemented Dataset Re-balancing by adding 5,000+ high-resolution samples from Stable Diffusion v1.4 and professional "Real" datasets, teaching the model to distinguish between "Studio Quality" and "Synthetic Artifacts."

🛠 Tech Stack
Language: Python 3.12

Deep Learning: PyTorch & Torchvision (ResNet50 Architecture)

Web Framework: Flask (Backend) + HTML5/CSS3 (Frontend)

Forensics: PIL (EXIF Metadata Extraction)

Infrastructure: NVIDIA CUDA 12.8 (RTX 5080)

📁 Project Structure
Plaintext
ai-fake-image-detector/
├── dataset/
│   ├── real/          # 9,000+ real photographs
│   └── fake/          # 9,000+ AI-generated images
├── templates/
│   └── index.html     # Responsive Web UI
├── model_train.py     # Fine-tuning script with Augmentation
├── app.py             # Flask server + Forensics Engine
├── fake_detector.pt   # Best model checkpoint (98.97% acc)
├── requirements.txt
└── README.md
🚀 Quick Start
1. Environment Setup
Bash
git clone https://github.com/<your-username>/ai-fake-image-detector.git
cd ai-fake-image-detector

python -m venv venv
# Windows:
venv\Scripts\activate
2. Specialized Installation (RTX 5080 / CUDA 12.8)
To support the Blackwell architecture, the PyTorch nightly build is required:

Bash
pip install -r requirements.txt
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
3. Training
Fine-tune the model on your custom dataset:

Bash
python model_train.py --epochs 7 --batch_size 32
4. Running the Dashboard
Bash
python app.py
Access the UI at: http://127.0.0.1:5000

📊 Example Response (JSON)
The API returns a confidence score paired with forensic metadata:

JSON
{
  "filename": "proof_01.jpg",
  "label": "real",
  "confidence_pct": 93.24,
  "ai_generated_pct": 6.76,
  "real_pct": 93.24,
  "metadata_info": "Make: Canon | Model: Canon EOS M50 | Software: Adobe Lightroom 12.4 | Lens: EF-M15-45mm"
}
🧠 Technical Deep Dive
Residual Learning: ResNet50's skip-connections allow the network to learn low-level texture details (skin pores vs. AI smoothing) without suffering from the vanishing gradient problem.

Forensics Engine: The _get_exif_data helper scans for binary headers. Authentic files typically contain Make and Model tags, whereas AI generators output "clean" pixel matrices with no hardware signature.

📜 License
MIT — Created for educational purposes.

🙏 Credits
ResNet50: Deep Residual Learning for Image Recognition (He et al., 2015).

Datasets: LFW & Stable Diffusion Faces.
