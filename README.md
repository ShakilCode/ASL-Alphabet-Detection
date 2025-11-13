# 🖐️ American Sign Language (ASL) Alphabet Detection 🔤

A **deep learning-based image classification** project that identifies American Sign Language (ASL) alphabets using a **Convolutional Neural Network (CNN)**.  
The model is built using **TensorFlow & Keras** and deployed with **Streamlit** for an interactive web interface.

---

## 📘 **Dataset**
- **Source:** [ASL Alphabet Dataset on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet/data)
- The dataset contains labeled images representing **A–Z** letters, along with **del**, **nothing**, and **space** categories.

---

## 🧠 **Project Overview**
This project detects hand signs of the **American Sign Language (ASL)** alphabet through an uploaded image.  
The trained CNN model classifies the image and displays:
- The **predicted alphabet**
- The **confidence level**
- A **bar chart** showing probabilities for all classes

---

## 💻 **Tech Stack**
- **Python**
- **TensorFlow / Keras**
- **NumPy**
- **Streamlit**

---

## 🚀 **How to Run the Project**
   ```bash
   python -m streamlit run app.py 
  ```
---

## 📊 **Model Details**

- Model: Convolutional Neural Network (CNN)
- Input Size: 180x180
- Output Classes: 29 (A–Z, del, nothing, space)
- Framework: TensorFlow & Keras

