# from lib.test.utils import TrackerParams
# import os
# from lib.test.evaluation.environment import env_settings
# from lib.config.bat.config import cfg, update_config_from_file


# def parameters(yaml_name: str, epoch=None):
#     params = TrackerParams()
#     prj_dir = env_settings().prj_dir
#     save_dir = env_settings().save_dir
#     # update default config from yaml file
#     yaml_file = os.path.join(prj_dir, 'experiments/bat/%s.yaml' % yaml_name)
#     update_config_from_file(yaml_file)
#     params.cfg = cfg
#     print("test config: ", cfg)

#     # template and search region
#     params.template_factor = cfg.TEST.TEMPLATE_FACTOR
#     params.template_size = cfg.TEST.TEMPLATE_SIZE
#     params.search_factor = cfg.TEST.SEARCH_FACTOR
#     params.search_size = cfg.TEST.SEARCH_SIZE

#     # Network checkpoint path
#     # params.checkpoint = os.path.join(save_dir, "checkpoints/train/bat/%s/BATrack_ep%04d.pth.tar" % (yaml_name, cfg.TEST.EPOCH))
#     params.checkpoint = os.path.join(prj_dir, "./models/BAT_%s.pth"%yaml_name)
#     # whether to save boxes from all queries
#     params.save_all_boxes = False

#     return params
from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.bat.config import cfg, update_config_from_file


def parameters(yaml_name: str, epoch: int, output_dir=None):#创建一个参数类并赋值，再返回的一个函数
    params = TrackerParams()
    prj_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir
    # update default config from yaml file
    yaml_file = os.path.join(prj_dir, 'experiments/bat/%s.yaml' % yaml_name)
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    # params.checkpoint = os.path.join(save_dir, "checkpoints/train/bat/%s/BATrack_ep%04d.pth.tar" % (yaml_name, cfg.TEST.EPOCH))
    # params.checkpoint = os.path.join(prj_dir, "./models/BAT_%s.pth"%yaml_name)
    if epoch < 10:
        params.checkpoint = os.path.join(prj_dir, f"./{output_dir}/BATrack_ep000{epoch}.pth.tar")
    else:
        params.checkpoint = os.path.join(prj_dir, f"./{output_dir}/BATrack_ep00{epoch}.pth.tar")
    # params.checkpoint = os.path.join(prj_dir, "./models/BAT_rgbt.pth")
    # #output/checkpoints/train/bat_/rgbt/BATrack_ep0060.pth.tar
    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params