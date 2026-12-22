from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = '/path/to/Tracking/LasHeR/got10k_lmdb'
    settings.got10k_path = '/path/to/Tracking/LasHeR/got10k'
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = '/path/to/Tracking/LasHeR/itb'
    settings.lasot_extension_subset_path_path = '/path/to/Tracking/LasHeR/lasot_extension_subset'
    settings.lasot_lmdb_path = '/path/to/Tracking/LasHeR/lasot_lmdb'
    settings.lasot_path = '/path/to/Tracking/LasHeR/lasot'
    settings.network_path = '/path/to/AST3-RGBT-Tracking/output/test/networks'    # Where tracking networks are stored.
    settings.nfs_path = '/path/to/Tracking/LasHeR/nfs'
    settings.otb_path = '/path/to/Tracking/LasHeR/otb'
    settings.prj_dir = '/path/to/AST3-RGBT-Tracking'
    settings.result_plot_path = '/path/to/AST3-RGBT-Tracking/output/test/result_plots'
    settings.results_path = '/path/to/AST3-RGBT-Tracking/output/test/tracking_results'    # Where to store tracking results
    settings.save_dir = '/path/to/AST3-RGBT-Tracking/output'
    settings.segmentation_path = '/path/to/AST3-RGBT-Tracking/output/test/segmentation_results'
    settings.tc128_path = '/path/to/Tracking/LasHeR/TC128'
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = '/path/to/Tracking/LasHeR/tnl2k'
    settings.tpl_path = ''
    settings.trackingnet_path = '/path/to/Tracking/LasHeR/trackingnet'
    settings.uav_path = '/path/to/Tracking/LasHeR/uav'
    settings.vot18_path = '/path/to/Tracking/LasHeR/vot2018'
    settings.vot22_path = '/path/to/Tracking/LasHeR/vot2022'
    settings.vot_path = '/path/to/Tracking/LasHeR/VOT2019'
    settings.youtubevos_dir = ''

    return settings

