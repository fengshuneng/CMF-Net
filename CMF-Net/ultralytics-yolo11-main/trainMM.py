
from ultralytics import YOLOMM


if __name__ == '__main__':
    model = YOLOMM('/home/robot/CMF-Net/CMF-Net.yaml')
    model.train(data='/home/robot/ultralytics-yolo11-20250601/ultralytics-yolo11-main/PTC_data/data-rgb-depth.yaml',
                epochs=200,batch=4,
                # modality='X', 
                # cache=True,
                imgsz=640,
                exist_ok=True,
                close_mosaic=10, 
                workers=4, 
                device='0', 
                model_scale='s',
                optimizer='SGD', 
                lr0=0.01,  
                weight_decay=0.0005,  
                momentum=0.937,  
                # patience=0, # set 0 to close earlystop.W
                # resume=True, 
                amp=False,  
                project='runs',name='train/ptc/CMF-Net')
