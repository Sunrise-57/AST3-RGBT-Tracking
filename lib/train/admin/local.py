class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/path/to/AST3-RGBT-Tracking'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/path/to/AST3-RGBT-Tracking/tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = '/path/to/AST3-RGBT-Tracking/pretrained_networks'
        self.got10k_val_dir = '/path/to/Tracking/LasHeR/got10k/val'
        self.lasot_lmdb_dir = '/path/to/Tracking/LasHeR/lasot_lmdb'
        self.got10k_lmdb_dir = '/path/to/Tracking/LasHeR/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/path/to/Tracking/LasHeR/trackingnet_lmdb'
        self.coco_lmdb_dir = '/path/to/Tracking/LasHeR/coco_lmdb'
        self.coco_dir = '/path/to/Tracking/LasHeR/coco'
        self.lasot_dir = '/path/to/Tracking/LasHeR/lasot'
        self.got10k_dir = '/path/to/Tracking/LasHeR/got10k/train'
        self.trackingnet_dir = '/path/to/Tracking/LasHeR/trackingnet'
        self.depthtrack_dir = '/path/to/Tracking/LasHeR/depthtrack/train'
        self.lasher_dir = '/path/to/Tracking/LasHeR/'
        self.visevent_dir = '/path/to/Tracking/LasHeR/visevent/train'
