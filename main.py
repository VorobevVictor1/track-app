import napari
from pymmcore_plus import CMMCorePlus

from pathlib import Path
from tomllib import TOMLDecodeError

from track.widgets.widget import MainWidget
import src.track.services.app_configuration as app_conf


if __name__ == "__main__":
    # load config
    try:
        cfg_path = Path("app_config.toml")
        app_conf.config_instance = app_conf.ConfigService.from_file(cfg_path)
    except TOMLDecodeError as e:
        raise TOMLDecodeError(f"Unable to initialize config: {e}")
    print(app_conf.config_instance.settings)

    if app_conf.config_instance.settings.apply_mm_patch:
        from patches.mm_camera_patch import apply_mm_live_view_patch
        from patches.napari_p_mark_patch import patch_napari_symbols

        # add thin cross symbol
        patch_napari_symbols()
        # fix grayscale live-view issue
        apply_mm_live_view_patch(app_conf.config_instance.settings.apply_mm_patch)

    # Create a `viewer`
    viewer = napari.Viewer()

    nmmw = viewer.window.add_plugin_dock_widget("napari-micromanager")
    mmc = CMMCorePlus.instance()

    mmc.loadSystemConfiguration(r"C:\Program Files\Micro-Manager\MMConfig_demo.cfg")
    # mmc.loadSystemConfiguration(r"C:\Program Files\Micro-Manager\touptek.cfg")
    # mmc.loadSystemConfiguration(r"C:\Program Files\Micro-Manager\cam_cong.cfg")
    mmc.setAutoShutter(False)
    mmc.setProperty("Camera", "PixelType", "32bitRGB")
    mmc.setProperty("Camera", "OnCameraCCDXSize", 4096)
    mmc.setProperty("Camera", "OnCameraCCDYSize", 2160)
    mmc.setExposure(50)

    # Instantiate your widget
    my_widg = MainWidget(viewer, mmc)

    # Add widget to `viewer`
    w = viewer.window.add_dock_widget(
        my_widg, name="COMET-FTA", menu=viewer.window.window_menu
    )
    w.title.close_button.hide()
    SCALE_BAR_LENGTH = 20  # in layer units
    is_scale_bar_visible = True
    viewer.canvas.overlays.scale_bar.length = SCALE_BAR_LENGTH
    viewer.canvas.overlays.scale_bar.visible = is_scale_bar_visible
    # delete min-max widget
    viewer.window.remove_dock_widget(viewer.window.dock_widgets["MinMax"])
    napari.run()
