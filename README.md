# SignVision Lab

Deep Learning Traffic Sign Recognition project with TensorFlow training pipeline, evaluation, ONNX export, and Streamlit prediction app.

## Generated with GenMB

This project was generated using [GenMB](https://genmb.com) - AI-powered application builder.

### Original Prompt

>   Create a complete Deep Learning project for Traffic Sign Recognition using TensorFlow in Python. The project must be fully runnable in VS Code and must use a dataset downloaded from this Google Drive link:

https://drive.google.com/file/d/1AwchGoBqK0G0zgRIzhJJTDTYt2ooh5qy/view?usp=drivesdk

STRICT RULES:
- Do NOT include any comments in code
- Output must print only essential logs in terminal
- No explanations, only working code
- Follow clean modular folder structure

PROJECT REQUIREMENTS:

1. Folder Structure:
project/
│── data/
│── models/
│── src/
│   │── train.py
│   │── preprocess.py
│   │── model.py
│   │── evaluate.py
│   │── utils.py
│── app.py
│── requirements.txt

2. Dataset Handling:
- Automatically download dataset from Google Drive using gdown
- Extract dataset
- Split dataset into train, validation, test (80/10/10)
- Resize all images to 224x224
- Normalize pixel values
- Apply augmentation (rotation, flip, zoom, brightness)

3. Model:
- Use MobileNetV2 pretrained on ImageNet
- Remove top layer
- Freeze base layers
- Add:
  GlobalAveragePooling
  Dense(128, relu)
  Dropout(0.5)
  Dense(num_classes, softmax)

4. Training:
- Optimizer: Adam
- Loss: categorical_crossentropy
- Batch size: 32
- Epochs: 25
- Use EarlyStopping and ModelCheckpoint
- Save best model in models/

5. Evaluation:
- Compute accuracy, precision, recall, F1 score
- Generate confusion matrix
- Plot training vs validation accuracy

6. Export:
- Save model in TensorFlow SavedModel format
- Convert to ONNX using tf2onnx

7. Real-Time Prediction:
- Build app.py using Streamlit
- Upload image → predict traffic sign class

8. requirements.txt must include:
tensorflow==2.15
opencv-python
numpy
pandas
matplotlib
seaborn
scikit-learn
albumentations
pillow
onnx
tf2onnx
onnxruntime
tensorboard
streamlit
gdown

9. Terminal Output:
- Print epoch loss and accuracy
- Print final evaluation metrics
- Print prediction result

10. Ensure:
- Code runs with "python src/train.py"
- No syntax errors
- No placeholder code
- Fully working pipeline end-to-end

## Getting Started

### Prerequisites

- Node.js 18+

### Running Locally

```bash
npm install
npm run dev
```

## Framework

This project uses **React**.

## License

MIT
