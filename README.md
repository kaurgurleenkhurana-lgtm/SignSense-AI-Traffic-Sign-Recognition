# SignSense AI – Traffic Sign Recognition for Autonomous Vehicles 🚦

An AI-powered Traffic Sign Recognition system built using **Python, TensorFlow, CNN and Flask**. The application identifies and classifies traffic signs into 43 different categories using a trained Convolutional Neural Network (CNN).

## 🚀 Project Overview

SignSense AI is a deep learning-based web application designed to recognize traffic signs from uploaded images. It demonstrates how computer vision and artificial intelligence can support traffic sign identification in intelligent transportation and autonomous driving systems.

## ✨ Key Features

- **Traffic Sign Recognition:** Predicts traffic signs from uploaded images.
- **43 Traffic Sign Classes:** Supports 43 categories from the GTSRB dataset.
- **CNN Model:** Uses a Convolutional Neural Network for image classification.
- **User Authentication:** Secure signup and login functionality.
- **Prediction Dashboard:** Displays traffic sign prediction results.
- **Prediction History:** Allows logged-in users to view previous predictions.
- **PDF Reports:** Download individual prediction reports.
- **Password Recovery:** Email-based password reset functionality.
- **Responsive Interface:** User-friendly web interface.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning model |
| CNN | Image classification |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| Flask | Web application |
| HTML, CSS, JavaScript | Frontend development |
| PostgreSQL / SQLite | Database |
| Git & GitHub | Version control |

## 📊 Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

- Training records: 39,209
- Testing records: 12,630
- Number of classes: 43
- Image input size: 32 × 32 pixels
- Image format used for model input: RGB

## 🤖 Model Architecture

The project uses a Convolutional Neural Network consisting of:

- Convolutional layers
- Batch Normalization
- Max Pooling
- Dropout layers
- Fully Connected Dense Layer
- Softmax Output Layer

The trained model is saved as:

`models/signsense_best_model.keras`

## 📁 Project Structure

```text
SignSense-AI-Traffic-Sign-Recognition/
│
├── app.py
├── requirements.txt
├── render.yaml
├── .gitignore
│
├── models/
│   └── signsense_best_model.keras
│
├── notebooks/
│   ├── 01_inspect_dataset.py
│   ├── 02_preprocess_dataset.py
│   ├── 03_build_cnn_model.py
│   ├── 04_train_cnn_model.py
│   ├── 05_evaluate_model.py
│   ├── 06_training_visualization.py
│   └── 07_predict_sign.py
│
├── outputs/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── training_accuracy.png
│   └── training_loss.png
│
└── web/
    ├── static/
    │   ├── css/
    │   └── js/
    │
    └── templates/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kaurgurleenkhurana-lgtm/SignSense-AI-Traffic-Sign-Recognition.git
```

### 2. Navigate to the project directory

```bash
cd SignSense-AI-Traffic-Sign-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a `.env` file in the project root and configure the required settings:

```env
SECRET_KEY=your_secret_key
DATABASE_URL=your_database_url
BREVO_API_KEY=your_brevo_api_key
BREVO_SENDER_EMAIL=your_verified_sender_email
BREVO_SENDER_NAME=SignSense AI
```

Keep your `.env` file private. Never upload API keys or database credentials to GitHub.

### 7. Run the application

```bash
python app.py
```

Open your browser and visit:

`http://127.0.0.1:5000/`

## 📈 Model Evaluation

The project includes model evaluation outputs such as:

- Training accuracy graph
- Training loss graph
- Confusion matrix
- Classification report

These results help evaluate the model's classification performance.

## 🔮 Future Improvements

- Real-time traffic sign recognition using a camera.
- Integration with video streams.
- Mobile application support.
- Improved performance under different lighting and weather conditions.
- Integration with autonomous vehicle systems.

## 👩‍💻 Author

**Gurleen Kaur**

BCA Student | AI/ML Enthusiast

GitHub: [kaurgurleenkhurana-lgtm](https://github.com/kaurgurleenkhurana-lgtm)

---

⭐ If you find this project interesting, consider giving this repository a star!