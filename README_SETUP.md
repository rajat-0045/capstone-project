# Suspicious Activity Recognition and Web Summarization

This project bundles Deep Learning models (YOLO and CNN) into a Flask web platform to analyze live and pre-recorded videos for suspicious acts (fires, weapons, accidents) and generates video summarizations.

## Complete Setup Instructions

### 1. Prerequisites
- **Python:** Please make sure you have Python 3.9 or 3.10 installed on your laptop. (Do not use python 3.12+ as TensorFlow bindings may conflict).
- **Git** (optional but helpful).

### 2. Environment Setup
It is highly recommended to isolate the project using a virtual environment. Open your terminal/command prompt in this folder and run:
```bash
python -m venv venv
```
Activate the environment:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install Dependencies
Run the following command to securely map and install all background libraries required for both the Flask web server and the Keras/PyTorch models:
```bash
pip install -r app_requirements.txt
```

### 4. Running the Project
Once all dependencies have finished downloading:
1. From the terminal, run the application:
```bash
python app.py
```
2. The terminal will display a local server address, typically `http://127.0.0.1:5000/`.
3. Open your web browser and click or paste that address to enter the dashboard.

### 5. Using the Applicaton
- First, **Register** a new account on the homepage if you don't already have one in `user_data.db`.
- **Log in** with those credentials.
- Navigate the portal to either upload a local video or connect to a live feed and select which YOLO weights you wish to evaluate with. 
