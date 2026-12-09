
# Construction PPE Detection

Lab Assignment 2 - Object Detection and Cloud Deployment

## Project Description

This application detects personal protective equipment
in construction site images using a fine-tuned YOLO11 Nano model.

## Training Configuration

- Model: YOLO11n
- Epochs: 20
- Image size: 640 x 640
- Batch size: 16
- GPU: Tesla T4
- Dataset: Construction-PPE

## Run Locally

pip install -r requirements.txt

streamlit run app.py

## Dataset and References

- Dataset: https://docs.ultralytics.com/datasets/detect/construction-ppe/
- Dataset license: CC BY 4.0
- Model: https://docs.ultralytics.com/models/yolo11/
- Ultralytics: https://github.com/ultralytics/ultralytics
- Streamlit: https://streamlit.io

## License

AGPL-3.0
https://www.gnu.org/licenses/agpl-3.0.html

This project is for educational purposes.
