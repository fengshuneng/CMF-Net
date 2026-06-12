from ultralytics import DepthGen

if __name__ == "__main__":
    data_yaml = "/home/robot/ultralytics-yolo11-20250601/ultralytics-yolo11-main/Magnetic-tile-defect-yolo/data.yaml"

    gen = DepthGen(
        weights='/home/robot/ultralytics-yolo11-20250601/ultralytics-yolo11-main/ref/Depth-Anything-V2-main/checkpoints/depth_anything_v2_vitb.pth', #填权重地址
        device='cuda:0',
        save_dir=None,  
        save_comparison=False,  
        save_npy=False,
        save_color=False,
        save_raw16=True,
        split=None,  
        batch_size=1,
        num_workers=0,
    )

    stats = gen.run(data_yaml)
    print(f"生成完成: 成功 {stats.success}/{stats.total}, 失败 {stats.failed}")
    if stats.failures:
        print("失败列表:")
        for path, err in stats.failures:
            print(f"- {path}: {err}")
