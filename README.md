# Traffic Flow Prediction using LSTM and GRU

A Deep Learning project for predicting short-term traffic flow using **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** networks. The project uses the **PEMS04** dataset from the Caltrans Performance Measurement System (PeMS) and compares the performance of both models on multivariate traffic sensor data.

---

## Project Overview

Traffic flow prediction is an important application in Intelligent Transportation Systems (ITS). Accurate forecasting helps reduce congestion, improve route planning, and support smart city infrastructure.

This project predicts the next traffic flow values using historical traffic data collected from 307 road sensors. Both LSTM and GRU models are trained and evaluated to determine the better-performing architecture.

---

## Features

- Traffic Flow Prediction using Deep Learning
- LSTM Model
- GRU Model
- Data Preprocessing and Normalization
- Sliding Window Sequence Generation
- Model Performance Evaluation
- Actual vs Predicted Visualization
- Streamlit Web Application
- Model Saving and Loading

---

## Dataset

**Dataset Used**

- **PEMS04 (Caltrans Performance Measurement System)**

### Dataset Information

- 307 Traffic Sensors
- 5-minute Interval Data
- Multivariate Time-Series Dataset
- Traffic Flow Prediction

### Additional Datasets

The repository also contains the following benchmark datasets for future experimentation:

- PEMS03
- PEMS07
- PEMS08

The experiments and evaluation presented in this project were performed using the **PEMS04** dataset.

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

---

## Project Structure

```text
Traffic-Prediction/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── PEMS03/
│   ├── PEMS04/
│   ├── PEMS07/
│   └── PEMS08/
│
├── notebooks/
│   ├── Traffic_Prediction.ipynb
│   ├── lstm_traffic_model.keras
│   ├── gru_traffic_model.keras
│   └── scaler.pkl
│
├── outputs/
│
└── images/
```

---

## Data Preprocessing

The following preprocessing steps were applied before model training:

- Selected Traffic Flow feature from the dataset
- Missing value verification
- Min-Max Normalization
- Sliding Window sequence generation
- Train-Test Split (80:20)

---

## Model Architecture

### LSTM

```
Input (12 × 307)

↓

LSTM (64)

↓

Dropout (0.2)

↓

Dense (307)
```

### GRU

```
Input (12 × 307)

↓

GRU (64)

↓

Dropout (0.2)

↓

Dense (307)
```

---

## Performance Comparison

| Model | MAE | RMSE | R² Score |
|-------|------:|------:|------:|
| LSTM | 23.38 | 37.21 | 0.9446 |
| GRU | **22.52** | **36.46** | **0.9469** |

### Conclusion

The **GRU model** achieved the best performance with:

- Lower Mean Absolute Error (MAE)
- Lower Root Mean Square Error (RMSE)
- Higher R² Score

Therefore, GRU was selected as the best-performing model for this dataset.

---

## Results

- Successfully predicted traffic flow for 307 traffic sensors.
- Achieved high prediction accuracy on unseen data.
- GRU slightly outperformed LSTM across all evaluation metrics.
- The models successfully captured temporal traffic patterns.

---

## Streamlit Application

The project includes a Streamlit web application that allows users to:

- Load trained models
- Upload traffic data
- Generate predictions
- Visualize prediction results

Run the application using:

```bash
streamlit run app.py
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Dhruvkaushik2810/Traffic-Prediction.git
```

Move to the project directory

```bash
cd Traffic-Prediction
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

### Windows

```bash
venv\Scripts\activate
```

Install required packages

```bash
pip install -r requirements.txt
```

---

## Future Work

Future improvements may include:

- Graph Neural Networks (GCN)
- Diffusion Convolutional Recurrent Neural Networks (DCRNN)
- Transformer-based Traffic Forecasting
- Real-time Traffic Prediction
- Weather-aware Prediction
- Interactive Dashboard
- Cloud Deployment
- Benchmark evaluation on PEMS03, PEMS07, and PEMS08 datasets

---

## Learning Outcomes

This project demonstrates practical implementation of:

- Time-Series Forecasting
- Deep Learning
- LSTM Networks
- GRU Networks
- Data Preprocessing
- Model Evaluation
- Streamlit Deployment

---

## Author

**Dhruv Kaushik**

B.Tech Computer Science (Artificial Intelligence & Machine Learning)

GLA University

GitHub: https://github.com/Dhruvkaushik2810

LinkedIn: *https://www.linkedin.com/in/dhruvkaushik2810/*

---

## License

This project is developed for educational and academic purposes.
