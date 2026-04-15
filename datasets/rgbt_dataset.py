
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.data.utils import check_det_dataset
def _setup_train_loader(self, data_cfg,args=None):
    data_info = check_det_dataset(self.data_cfg)
    train_path = data_info['train']

    cfg = get_cfg(cfg=DEFAULT_CFG, overrides=self.yolo.overrides)
    cfg.imgsz = 640
    stride = int(self.model.stride.max() if hasattr(self.model, 'stride') else 32)

    dataset = build_yolo_dataset(cfg, train_path, args.batch_size, data_info, mode='train', rect=False, stride=stride)
    loader_result = build_dataloader(dataset, args.batch_size, workers=4, shuffle=True, rank=-1)

