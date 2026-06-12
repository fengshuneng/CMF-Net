import warnings
warnings.filterwarnings('ignore')
import os
from ultralytics import YOLO, YOLOMM

if __name__ == '__main__':
    # choose your yaml file
    model_scale = os.getenv('MODEL_SCALE', 's')
    model = YOLOMM(
        '/home/robot/CMF-Net/CMF-Net.yaml',
        model_scale=model_scale,
    )
    model.info(detailed=True)
    model.profile(imgsz=[640, 640], channels=6, modality='Dual')
    model.fuse()
