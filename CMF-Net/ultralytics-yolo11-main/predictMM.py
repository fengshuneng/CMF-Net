

from ultralytics import YOLOMM
model = YOLOMM('/home/zhizi/work/multimodel/ultralyticmm/ultralyticsmm/ResTest/YOLOMM/weights/best.pt')

# 测试双模态预测
print("=== 测试双模态预测 ===")
model.predict(['/home/zhizi/work/multimodel/ultralyticmm/00002_rgb.png',
               '/home/zhizi/work/multimodel/ultralyticmm/00002_ir.png'
               ],
              project ='ResTest',
              name='dual_modal_test',
              save=True,
              exist_ok=True
              )

# 测试单模态RGB预测
print("\n=== 测试单模态RGB预测 ===")
model.predict('/home/zhizi/work/multimodel/ultralyticmm/00002_rgb.png',
              project ='ResTest',
              name='single_modal_rgb_test',
              save=True,
              modality='rgb',
              exist_ok=True
              )

# 测试单模态红外预测  
print("\n=== 测试单模态红外预测 ===")
model.predict('/home/zhizi/work/multimodel/ultralyticmm/00002_ir.png',
              project ='ResTest',
              name='single_modal_ir_test',
              save=True,
              modality='X',
              exist_ok=True
              )