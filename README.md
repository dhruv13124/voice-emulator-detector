🎤 Voice Emulator Detector

A machine learning–based system that detects whether a given voice sample is real human speech or AI-generated/emulated, helping identify deepfake audio, impersonation, and voice spoofing.

⸻

🚀 Features
	•	🎧 Detects AI-generated, synthesized, or cloned voices
	•	🔊 Accepts multiple audio formats (.wav, .mp3, etc.)
	•	🤖 Uses a trained deep-learning model for classification
	•	🧹 Includes preprocessing, feature extraction & inference pipeline
	•	⚡ Fast prediction with confidence score
	•	📦 Model file handled using Git LFS (over 100 MB)

⸻

🛠 Tech Stack
	•	Python
	•	PyTorch / TensorFlow (your model framework)
	•	Librosa for audio processing
	•	NumPy • Pandas • Scikit-learn
	•	Git LFS for managing .pt model file

⸻

📁 Project Structure

voice-emulator-detector/
│
├── model/
│   └── model.pt              # Trained ML model (Git LFS)
│
├── src/
│   ├── preprocessing.py      # Audio cleanup & feature extraction
│   ├── inference.py          # Detection logic
│   └── utils.py              # Helper functions
│
├── samples/
│   ├── real/                 # Real human voice samples
│   └── fake/                 # AI/emulated samples
│
├── requirements.txt
├── README.md
└── main.py                   # Main script to run prediction


⸻

▶️ How to Run

1️⃣ Install dependencies

pip install -r requirements.txt

2️⃣ Run the detector

python main.py --audio samples/test.wav

3️⃣ Example Output

Prediction: AI-Generated Voice
Confidence: 92.4%


⸻

📦 Model File (Git LFS)

This project uses a .pt model file larger than 100MB.
To clone this repo correctly:

git lfs install
git clone <repository-url>


⸻

📊 Dataset

The model is trained using:
	•	Real voice recordings
	•	AI-generated/cloned voices from TTS models and voice-emulation tools
	•	Balanced sets for accurate classification


⸻

🔮 Future Work
	•	Web interface or mobile app
	•	Real-time microphone voice detection
	•	Multi-language support
	•	More robust dataset

⸻

👨‍💻 Author

Dhruv Jangid
Computer Science student passionate about AI, ML, and real-world system development.
