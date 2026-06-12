
from ultralytics import YOLOMM

model = YOLOMM('/home/robot/ultralytics-yolo11-20250601/runs/train/pcb/yolo11s-mm-mid-fp3p4/weights/best.pt')
model.val(data='/home/robot/ultralytics-yolo11-20250601/ultralytics-yolo11-main/PCB_data/data-rgb-edge.yaml',
          split='val',device='0',
  
          project='runs',
          name='Val/pcb/yolo11s-mm-mid-fp3p4')