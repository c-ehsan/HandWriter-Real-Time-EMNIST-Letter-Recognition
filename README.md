# 🖋️ HandWriter: Real-Time EMNIST Letter Recognition

HandWriter is a deep learning project that recognizes **handwritten English letters** in real time.  
It’s powered by a **Convolutional Neural Network (CNN)** trained on the **EMNIST Letters** dataset.  
Users can **draw letters with their mouse**, and the model predicts them live or on command.

---

## 🚀 Features
- 🧠 **CNN Model** trained on EMNIST Letters for accurate predictions  
- 🎨 **Interactive Drawing Canvas** (using Tkinter / OpenCV / etc.)  
- ⚡ **Real-time or on-demand prediction**  
- 📊 Display of model confidence  
- 💾 Easy to retrain with your own data  

---

## 🧰 Tech Stack
- **Python 3.x**
- **TensorFlow / Keras**
- **NumPy, Matplotlib**
- **Tkinter** (for GUI)
- **EMNIST Letters dataset**

---

## 🧪 How It Works
1. The CNN model is trained on EMNIST Letters (26 English letters).  
2. The user draws a letter on the canvas.  
3. The image is resized and normalized before being passed to the model.  
4. The model predicts the most likely letter and shows it in the UI.

---

## 🖼️ Demo
(Add GIF or screenshot here)

---

## ⚙️ Installation
```bash
git clone https://github.com/<your-username>/HandWriter.git
cd HandWriter
pip install -r requirements.txt
python main.py
