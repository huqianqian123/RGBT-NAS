from click.core import batch

from ultralytics import YOLO
if __name__ == '__main__':
    model = YOLO('yolo11n.pt')
    results = model.train(
        data="LLVIP.yaml",  # 数据集路径配置文件
        epochs=200,  # 建议先跑100轮观察收敛renw
        imgsz=640,  # 红外图像通常不需要太大，640足够
        batch=16,  # 根据显存调整
        device=0,  # GPU 索引
        project='Baseline-RGB',  # 项目名称
        exist_ok=True,
        name = 'RGB-Baseline'
    )
