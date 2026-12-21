# SIGNOVA AI — Indian Sign Language Recognition System

SIGNOVA AI is a real-time Indian Sign Language (ISL) recognition platform combining MediaPipe 21-point hand landmark extraction, machine learning training (Random Forest, RBF-Kernel SVM, and Sequential LSTM/RNN), SQLite persistence, and a light-theme React workspace.

## Architecture

- **Frontend (`src/`)**: React 19, Vite, TypeScript, Tailwind CSS, Recharts, and `@mediapipe/tasks-vision` (browser HandLandmarker for live webcam and image/video frame preprocessing).
- **Integrated Node/ML Backend (`server.ts` & `server/`)**: Express, WebSockets (`ws`), Node 22 built-in SQLite (`storage/signova.db`), ZIP/TAR/CSV archive inspection, and real ML training/inference running on port `3000`.
- **Local Python FastAPI Backend (`backend/`)**: Complete Python implementation (`FastAPI`, `OpenCV`, `MediaPipe Hands`, `scikit-learn`, `TensorFlow/Keras LSTM`, `SQLite`) for local Windows 11 execution.

---

## Windows 11 Local Setup (PowerShell)

### 1. Install Frontend & Node Dependencies
```powershell
npm install
```

### 2. Create Python Virtual Environment & Install Backend Dependencies
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Start the Python FastAPI Backend
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Start the Frontend (in a second PowerShell terminal)
```powershell
cd ..
npm run dev
```
Or run the integrated Node/ML server directly without Python:
```powershell
npm run dev
```
Open `http://localhost:3000` in Chrome or Edge.

### 5. Upload or Inspect an ISL Dataset
- Open **Dataset Manager** in the sidebar.
- Drag & drop a `.zip`, `.tar`, `.tar.gz`, `.csv`, image, or `.mp4` dataset, **or** enter the local path to your downloaded Hugging Face ISL dataset folder and click **Inspect Local Folder**.
- Verify detected classes or configure CSV label columns if prompted.

### 6. Preprocess Dataset Samples
- Click **Extract MediaPipe Landmarks** in **Dataset Manager**.
- Every image or video is processed through MediaPipe Hands to extract normalized 21-point coordinates for Left and Right hands and saved to SQLite.

### 7. Train the Machine Learning Model
- Open **Model Training** in the sidebar.
- Select **Random Forest**, **SVM (RBF Kernel)**, or **Sequential LSTM/RNN**.
- Choose the classes to include, set split ratios and hyperparameters, and click **Start Training**.

### 8. Evaluate the Trained Model
- Open **Model Analytics** (or click **Re-Evaluate Active Model**).
- Inspect genuine Training, Validation, and Held-Out Test accuracy, macro Precision/Recall/F1, Confusion Matrix, per-class breakdown, and inference latency.

### 9. Start Live Webcam Recognition & Conversation Mode
- Open **Live Recognition** or **Conversation Mode**.
- Click **Start Camera**, grant webcam permission, and perform trained ISL signs to view real-time predictions, confidence scores, sentence building, and text-to-speech output.
