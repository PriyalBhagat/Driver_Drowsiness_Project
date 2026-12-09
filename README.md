
# Driver Drowsiness Detection Using Machine Learning

## Project Overview
This project is a Driver Drowsiness Detection system that identifies whether a driver is Active or Fatigued based on an uploaded facial image.

Two machine learning approaches are implemented and compared:
1. Convolutional Neural Network (CNN)
2. Histogram of Oriented Gradients (HOG) with Support Vector Machine (SVM)

The project provides a Flask-based web application where users can upload an image and receive predictions from both models.

## Technologies Used
- Python
- TensorFlow / Keras
- Scikit-learn
- OpenCV / Image Processing
- HOG Feature Extraction
- Flask
- NumPy
- Pillow

## Models and Performance

| Model | Test Accuracy |
|---|---:|
| HOG + SVM | 83.33% |
| CNN | 81.29% |

## Project Structure

Driver_Drowsiness_Project/
- models/
  - best_drowsiness_cnn.keras
  - hog_svm_model.joblib
- static/
- templates/
- app.py
- requirements.txt
- README.md
- .gitignore

## Features
- Upload a driver's facial image.
- Predict Active or Fatigue using CNN.
- Predict Active or Fatigue using HOG + SVM.
- Display predictions through a Flask web interface.
- View project insights.

## Installation and Setup

1. Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project directory:

   cd Driver_Drowsiness_Project

3. Create a virtual environment:

   python -m venv venv

4. Activate the environment:

   venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

6. Run the application:

   python app.py

7. Open your browser and visit:

   http://127.0.0.1:5000/

## Models
The trained CNN and HOG + SVM models are stored in the models folder.

## Future Improvements
- Real-time driver monitoring.
- Improved model accuracy.
- Enhanced user interface.
- Integration with camera-based detection.

## Author
Priyal Bhagat
