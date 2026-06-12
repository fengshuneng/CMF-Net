import warnings, os

warnings.filterwarnings('ignore')
from ultralytics import YOLO



if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data='/home/robot/ultralytics-yolo11-20250601/ultralytics-yolo11-main/Magnetic-tile-defect-yolo/data-single.yaml ',
                cache=False,
                imgsz=640,
                epochs=200,
                batch=8,
                model_scale='s',
                close_mosaic=10, 
                workers=4, 
                device='0', 
                optimizer='SGD', 
                lr0=0.01,  
                weight_decay=0.0005,  
                momentum=0.937,  
                # patience=0,
                # resume=True, 
                amp=False,  
                # fraction=0.2,
                project='ResTest',
                name='Train/Magnetic-tile/yolo11.yaml',
                )
  