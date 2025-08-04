# 🌼 Image Classifier Project

This project is an image classification application that utilizes a pre-trained deep learning model to predict the class of an input image. The model is built using **TensorFlow** and **TensorFlow Hub**.

---

## 🚀 Features

- ✅ Load a pre-trained TensorFlow model (`.h5`)
- 🖼️ Process images to match the model's input format
- 🔢 Predict the top-K most probable classes
- 🏷️ Map predicted class indices to human-readable labels via a JSON file

---

## 📁 Project Structure

```
Image-Classifier-Project-Tensorflow/
├── assets/                         
├── test_images/                    # Example images for testing
├── Project_Image_Classifier_Project.ipynb  # Jupyter notebook for training/testing
├── label_map.json                  # Maps class indices to readable class names
├── model.h5                        # Trained TensorFlow model
└── predict.py                      # CLI script to make predictions
```

---

## 📦 Requirements

Install dependencies via pip:

```bash
pip install tensorflow tensorflow-hub numpy matplotlib pillow argparse
```

---

## 🧠 Files

- `predict.py`  
  A script to load a model and classify an input image from the command line.

- `Project_Image_Classifier_Project.ipynb`  
  Jupyter notebook used for model training, evaluation, and saving.

- `label_map.json`  
  A JSON file mapping class indices to human-readable labels (e.g., "1": "rose").

- `model.h5`  
  Trained Keras model using a TensorFlow Hub feature extractor.

---

## 🏃 Usage

### 🔹 Basic Command

```bash
python predict.py <image_path> <model_path>
```

### 🔹 With Optional Arguments

```bash
python predict.py <image_path> <model_path> --top_k 3 --category_names label_map.json
```

### 🔹 Arguments

- `<image_path>`: Path to the image you want to classify.
- `<model_path>`: Path to the saved `.h5` model.
- `--top_k`: *(optional)* Number of top predictions to return (default = 5).
- `--category_names`: *(optional)* Path to JSON file mapping class indices to names (default = `label_map.json`).

---

## 📊 Example

```bash
python predict.py test_images/orchid.jpg model.h5 --top_k 3 --category_names label_map.json
```

### Example Output

```
[[0.85 0.10 0.05]]
[[15 27 8]]
```

- First array: Probabilities of top-3 predictions
- Second array: Corresponding class indices (mapped to names if `--category_names` is provided)

---

## 📌 Notes

- Make sure your model (`model.h5`) is trained and exported **before** using `predict.py`.
- The `label_map.json` must match the class indices of your trained model.
- Use `argparse` to handle command line input cleanly and reliably.

---

## 📜 License

This project is open-source and available for modification and distribution.

---

## 🙋 Contact

Feel free to open an issue or contribute via pull request if you'd like to improve or expand this project.