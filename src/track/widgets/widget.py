from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import napari
    from src.track.data_model.grain_cls import Grain

from pathlib import Path
from pymmcore_plus import CMMCorePlus
from useq import MDASequence, ZAboveBelow, Position

from magicgui.widgets import Container, create_widget, ComboBox, PushButton, CheckBox
from src.track.widgets.objectives_combo import ObjectivesWidget
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QHBoxLayout

# from napari.qt.threading import create_worker
from napari.utils.notifications import show_warning, show_info, show_error

from src.track.data_model.data_models import (
    # OutputTranforms2D,
    # SegmentationImageData,
    SegmentationRequestClassic,
    SegmentationRequestNN,
    # SegmentationResult,
    CalculationRequest,
    SaveCalcData,
    ROIType,
)
from src.track.connector.grain_layers_connector import NapariGrainConnector, LayerRole
from src.track.services.segmentation import (
    SegmentationServiceClassic,
    # SegmentationServiceNN,
)  # TODO: add segmentation mode selection
from src.track.services.calculations import CalculationService
from src.track.services.layers import NapariLayersService
from src.track.services.roi_processing import (
    shapes_to_mask_and_area,
    points_to_mask,
    gen_circle_coords,
)
from src.track.services import app_configuration as app_conf
from src.track.services.data_io import (
    uppend_result_table,
    save_source_data,
    save_screenshots,
    read_result_table,
)
from src.track.services.stack_capture import StackMaker
from src.track.services.focus_stacking import FocusStacker
from src.track.widgets.grain_creation_wizard import ObjectWizard, ObjectivesError
from src.track.widgets.grain_exists_warn import check_grain_exists
from src.track.widgets.results_table import ResultsTableWindow


class MainWidget(Container):
    def __init__(self, viewer: "napari.Viewer", mmc_core: CMMCorePlus):
        super().__init__()

        self._viewer = viewer
        self.grains_connector = NapariGrainConnector(self._viewer)
        self._mmc = mmc_core
        try:
            self._mmc.mda.events.sequenceStarted.disconnect()
            self._mmc.mda.events.sequenceFinished.disconnect()
            self._mmc.mda.events.frameReady.disconnect()
        except TypeError:
            # MDA event wasnt connected to anything
            pass
        self._mmc.mda.events.frameReady.connect(self.on_mda_frame)
        self._mmc.mda.events.sequenceFinished.connect(self.on_mda_finished)

        self._frame_buffer = []
        self._pos_before_mda: Position = Position(
            x=self._mmc.getXPosition(),
            y=self._mmc.getYPosition(),
            z=self._mmc.getZPosition(),
        )

        self._segmentation_service = SegmentationServiceClassic()
        self._layers_service = NapariLayersService(self._viewer)
        self._calculations_service = CalculationService()
        self._focus_stacking_service = FocusStacker()

        if app_conf.config_instance is not None:
            self._config_service = app_conf.config_instance
        else:
            raise ValueError("Config object is not initialized")

        self._res_tbl_wndw: ResultsTableWindow = ResultsTableWindow(parent=self.native)
        self.next_grain_num: int
        data = read_result_table(
            Path(self._config_service.settings.sample_dir).resolve() / "results.csv"
        )
        self._res_tbl_wndw.set_data(data[1:], data[0])
        try:
            self.next_grain_num = int(data[-1][0].split("_")[0]) + 1
        except ValueError:
            self.next_grain_num = 1

        self._worker = None
        self._current_segm_request: (
            SegmentationRequestClassic | SegmentationRequestNN | None
        ) = None
        self._current_calc_request: CalculationRequest | None = None
        self._last_output_layer_name: str | None = None

        self._build_ui()

        self._assign_btns_callbacks()

        # append into/extend the container with widgets
        # shown on screen in this order
        self.extend(
            [
                self._create_grain_button,
                self._grains,
                # self._magnification_combo,
                self._btn_edit_roi,
                self._btn_exclude_roi,
                self._btn_edit_tracks,
                self._btn_edit_lengths,
                self._manual_calc_button,
                self._density_output,
                self._tracks_num_output,
                self._area_output,
                self._save_current_buton,
                self._btn_open_res_tbl,
                self._z_stack,
                self._focus_stack,
                self._load_widg,
                # self._swap_chb,
                # self._hide_prev_chb,
                self._btn_remove_curr_gr,
                # self._sigma_slider,
                # self._gray_slider,
                # self._run_button,
            ]
        )
        self.native.layout().insertWidget(2, self._magnification_combo)
        self.native.layout().insertLayout(
            len(self.native.layout()) - 1, self._chb_layout
        )

    def _build_ui(self):
        """Initializes ui elements for widget"""
        # self._sigma_slider = create_widget(
        #     label="Sigma",
        #     annotation=float,
        #     options={
        #         "value": 25.0,
        #         "min": -50.0,
        #     },
        # )
        # self._gray_slider = create_widget(
        #     label="Gray level", annotation=int, options={"value": 128}
        # )
        self._density_output = create_widget(
            label="Tracks density num/um^2",
            annotation=float,
            is_result=True,
            options={"value": 0.0},
        )
        self._tracks_num_output = create_widget(
            label="Amount of tracks",
            annotation=int,
            is_result=True,
            options={"value": 0},
        )
        self._area_output = create_widget(
            label="ROI area in um^2",
            annotation=float,
            is_result=True,
            options={"value": 0},
        )
        self._magnification_combo: ObjectivesWidget = ObjectivesWidget(
            parent=self.native,
        )
        self._create_grain_button: PushButton = PushButton(text="Create grain")
        # self._run_button = create_widget(
        #     label="Auto calculation", widget_type="PushButton"
        # )
        self._manual_calc_button: PushButton = PushButton(text="Calculate density")
        self._save_current_buton: PushButton = PushButton(text="Save grain data")
        self._load_widg = create_widget(
            label="Load data",
            annotation=Path,
            options={"mode": "rm"},
            value=self._config_service.settings.sample_dir,
        )
        self._focus_stack: PushButton = PushButton(text="Focus stack")
        self._z_stack: PushButton = PushButton(text="Z stack")
        self._swap_chb: CheckBox = CheckBox(text="Swap refl&trans")
        self._hide_prev_btn: PushButton = PushButton(text="Select preview")
        self._chb_layout: QHBoxLayout = QHBoxLayout()
        self._chb_layout.addWidget(self._swap_chb.native)
        self._chb_layout.addWidget(self._hide_prev_btn.native)
        self._grains = ComboBox(
            label="Current grain",
            choices=self.grains_connector._bindings_dict.keys(),
            value=None,
            nullable=True,
        )
        self._btn_edit_roi: PushButton = PushButton(text="Edit ROI")
        self._btn_exclude_roi: PushButton = PushButton(text="Toggle include type")
        self._btn_edit_tracks: PushButton = PushButton(text="Count tracks")
        self._btn_edit_lengths: PushButton = PushButton(text="Measure lengths")
        self._btn_open_res_tbl: PushButton = PushButton(text="Results table")
        self._btn_remove_curr_gr: PushButton = PushButton(text="Remove active grain")

    def _assign_btns_callbacks(self):
        # assign callbacks to keys
        @self._viewer.bind_key("Control-1", overwrite=False)
        def _create_grain_key_bind(viewer):
            self._create_grain()

        @self._viewer.bind_key("Control-2", overwrite=False)
        def _edit_roi(viewer):
            self._activate_layer(LayerRole.ROI_SHAPES_INTERACTIVE)

        @self._viewer.bind_key("Control-3", overwrite=False)
        def _edit_tracks(viewer):
            layer = self._activate_layer(LayerRole.TRACK_POINTS_INTERACTIVE)
            if layer is not None:
                layer.mode = "add"

        @self._viewer.bind_key("Control-4", overwrite=False)
        def _edit_lengths(viewer):
            layer = self._activate_layer(LayerRole.LENGTHS_SHAPES)
            if layer is not None:
                layer.mode = "add_line"

        @self._viewer.bind_key("Control-5", overwrite=False)
        def _calc(viewer):
            self._calc_manual()

        @self._viewer.bind_key("Control-6", overwrite=False)
        def _save_res(viewer):
            self._save_grain_data()

        @self._viewer.bind_key("Control-P", overwrite=False)
        def _prev_l(viewer):
            self._select_preview()

        # assign callbacks to buttons
        self._create_grain_button.clicked.connect(_create_grain_key_bind)
        # self._run_button.clicked.connect(self._start_segmentation)
        self._swap_chb.changed.connect(self._align_layers)
        self._manual_calc_button.clicked.connect(_calc)
        self._save_current_buton.clicked.connect(_save_res)
        self._load_widg.changed.connect(self._load_files)
        self._focus_stack.clicked.connect(self._stack_imgs)
        self._z_stack.clicked.connect(self._capture_z_stack)
        self._grains.changed.connect(self.grains_connector.set_active_grain)
        self._btn_edit_roi.clicked.connect(_edit_roi)
        self._btn_edit_tracks.clicked.connect(_edit_tracks)
        self._btn_edit_lengths.clicked.connect(_edit_lengths)
        self._btn_exclude_roi.clicked.connect(self._toggle_roi_type)
        self._btn_open_res_tbl.clicked.connect(self._open_res_tbl_wndw)
        self._btn_remove_curr_gr.clicked.connect(self._remove_active)
        try:
            self._magnification_combo._combo._combo.currentIndexChanged.connect(
                self._schedule_viewer_fit
            )
        except AttributeError:  # Objective device is not found
            self._magnification_combo._combo.currentIndexChanged.connect(
                self._schedule_viewer_fit
            )
        self._hide_prev_btn.clicked.connect(_prev_l)

    def _schedule_viewer_fit(self):
        QTimer.singleShot(0, lambda: self._viewer.fit_to_view(margin=0.01))

    def get_scale(self):
        return self._mmc.getPixelSizeUm()

    def _create_grain(self):
        try:
            self.wizard = ObjectWizard(
                parent=self._viewer.window._qt_viewer,
                default_id=self.next_grain_num,
                microscope_controller=self._mmc,
            )
            self.wizard.show()

            self.wizard.objectCreated.connect(self._on_created_grain)
            self.wizard.rejected.connect(self._on_grain_creation_reject)
        except ObjectivesError as err:
            show_error(str(err))

    def add_grain_to_workscope(self, grain: "Grain"):
        new_binding = self.grains_connector.create_grain_binding(grain, "micrometer")
        tr = (
            grain.refl_surface_image.shape[0] * 0.25,
            grain.refl_surface_image.shape[1] * 1.25,
        )
        new_binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE].add(
            data=gen_circle_coords(962.0, 1 / grain.images_scale) + tr,
            shape_type="ellipse",
        )

    def _on_created_grain(self, grain: "Grain"):
        self.add_grain_to_workscope(grain)
        self._grains.choices = self.grains_connector._bindings_dict.keys()
        self._grains.value = grain.number
        self.next_grain_num = grain.number + 1

        self.wizard = None
        self._align_layers()

    def _on_grain_creation_reject(self):
        self.wizard = None

    def _remove_active(self):
        if self.grains_connector.active_grain_binding is not None:
            self.grains_connector.remove(self._grains.value)
            self._grains.choices = self.grains_connector._bindings_dict.keys()
            self._grains.value = self._grains.choices[-1]

    def _activate_layer(self, layer_role: LayerRole):
        if self.grains_connector.active_grain_binding is not None:
            curr_bind = self.grains_connector.active_grain_binding
        else:
            show_warning("Please, select an active grain.")
            return
        self._viewer.layers.selection.select_only(curr_bind.layers_dict[layer_role])
        return curr_bind.layers_dict[layer_role]

    def _toggle_roi_type(self):
        if self.grains_connector.active_grain_binding is not None:
            curr_bind = self.grains_connector.active_grain_binding
        else:
            show_warning("Please, select an active grain.")
            return
        sh_layer = curr_bind.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE]
        col_idx = sh_layer.features.columns.get_loc("roi_type")
        cur_features = sh_layer.features.copy()
        for item in sh_layer.selected_data:
            cur_item = cur_features["roi_type"][item]
            cur_features.iloc[item, col_idx] = ROIType(-1 * cur_item.value)
        sh_layer.features = cur_features
        sh_layer.refresh_colors()

    def _open_res_tbl_wndw(self):
        if not hasattr(self._res_tbl_wndw, "model"):
            data = read_result_table(
                Path(self._config_service.settings.sample_dir).resolve() / "results.csv"
            )
            self._res_tbl_wndw.set_data(data[1:], data[0])

        self._res_tbl_wndw.show()
        self._res_tbl_wndw.raise_()
        self._res_tbl_wndw.activateWindow()

    # Start of auto_counting fucntions -------------------------------------
    def _hide_comments_in_vscode(self):
        # def _start_segmentation(self):
        #     """Starts segmentation worker process"""
        #     if self._worker is not None and self._worker.is_running:
        #         return

        #     try:
        #         segm_request, calc_request = self._build_requests()
        #     except ValueError as exc:
        #         show_warning(str(exc))
        #         return

        #     self._current_segm_request = segm_request
        #     self._current_calc_request = calc_request
        #     self._run_button.enabled = False

        #     worker = create_worker(
        #         self._segmentation_service.run, segm_request, _start_thread=False
        #     )
        #     worker.returned.connect(self._on_segmentation_result)
        #     worker.errored.connect(self._on_segmentation_error)
        #     worker.finished.connect(self._on_worker_finished)

        #     self._worker = worker
        #     worker.start()

        # def _build_requests(
        #     self,
        # ) -> tuple[SegmentationRequestClassic | SegmentationRequestNN, CalculationRequest]:
        #     """Creates a data snapshot for segmentation worker"""
        #     # prepare images
        #     if self.grains_connector.active_grain_binding is not None:
        #         curr_bind = self.grains_connector.active_grain_binding
        #         curr_grain = curr_bind.grain
        #     refl_layer = curr_bind.layers_dict[LayerRole.REFL_SURFACE_IMAGE]
        #     tr_layer = curr_bind.layers_dict[LayerRole.TRANSM_SURFACE_IMAGE]

        #     refl_img = curr_grain.refl_surface_image
        #     tr_img = curr_grain.transm_surface_image

        #     if not self._swap_chb.value:
        #         right_layer = tr_layer
        #         right_img = tr_img
        #     else:
        #         right_layer = refl_layer
        #         right_img = refl_img

        #     # prepare ROI mask
        #     roi_shapes_layer = curr_bind.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE]
        #     mask, area = shapes_to_mask_and_area(
        #         roi_shapes_layer, right_img.shape[:2], right_layer.world_to_data
        #     )

        #     # prepare objective scale
        #     px_per_um = 1 / self.get_scale()

        #     image_transforms = OutputTranforms2D(
        #         affine_matrix=right_layer.affine,
        #         scale=right_layer.scale,
        #         translate=right_layer.translate,
        #     )
        #     grain_number = curr_grain.number

        #     image_data = SegmentationImageData(
        #         reflected_img=refl_img,
        #         transmitted_img=tr_img,
        #         roi_mask=mask,
        #         output_layer_name=f"{grain_number}_segmented",
        #         transforms=image_transforms,
        #     )
        #     segm_request = SegmentationRequestClassic(
        #         segmentation_image_data=image_data,
        #         sigma=self._sigma_slider.value,
        #         gray_level=self._gray_slider.value,
        #     )
        #     calc_request = CalculationRequest(
        #         roi_mask=mask, px_per_um=px_per_um, area_px=area
        #     )
        #     return segm_request, calc_request

        # def _on_segmentation_error(self, exc):
        #     show_warning(f"Segmentation failed: {exc}")

        # def _on_worker_finished(self, status=None):
        #     self._worker = None
        #     self._current_segm_request = None
        #     self._run_button.enabled = True

        # def _on_segmentation_result(self, result: SegmentationResult):
        #     # add segmentation result to calculation request
        #     self._current_calc_request.tracks_map = result.labels

        #     segm_request = self._current_segm_request

        #     name = segm_request.segmentation_image_data.output_layer_name
        #     output_tranform = segm_request.segmentation_image_data.transforms
        #     # Update existing layer (if present) or add new labels layer
        #     self._layers_service.upsert_labels(
        #         result.labels,
        #         name,
        #         output_tranform,
        #     )
        #     self._last_output_layer_name = name

        #     calc_result = self._calculations_service.process_calc_request(
        #         self._current_calc_request
        #     )

        #     self._tracks_num_output.value = calc_result.num_of_tracks
        #     self._density_output.value = calc_result.tracks_density
        #     self._area_output.value = calc_result.area_um

        #     self._current_calc_request = None
        pass

    # End of auto counting functions ----------------------------------------
    def _align_layers(self):
        if self.grains_connector.active_grain_binding is not None:
            curr_bind = self.grains_connector.active_grain_binding
        else:
            show_warning("Please, select an active grain.")
            return
        refl_image_layer = curr_bind.layers_dict[LayerRole.REFL_SURFACE_IMAGE]
        tr_image_layer = curr_bind.layers_dict[LayerRole.TRANSM_SURFACE_IMAGE]

        if refl_image_layer is None or tr_image_layer is None:
            show_warning("Something went wrong. There is nothing to allign")
            return

        # if not checked then base mode: trans on the right, refl on the left
        if not self._swap_chb.value:
            left_layer = refl_image_layer
            right_layer = tr_image_layer
        else:
            left_layer = tr_image_layer
            right_layer = refl_image_layer

        try:
            translation = self._layers_service.calc_layer_translation(left_layer)
        except Exception as exc:
            show_warning(f"Translation calculation failed: {exc}")
            return

        other_layers = []
        try:  # this layer may be not created yet
            other_layers.append(curr_bind.layers_dict[LayerRole.TRACK_PITS_LABELS])
        except:
            pass

        self._layers_service.align_layers(
            left_layer=left_layer,
            right_layer=right_layer,
            other_layers=other_layers,
            translation=translation,
        )

        self._viewer.fit_to_view(margin=0.01)

    def _select_preview(self):
        try:
            preview_id = self._viewer.layers.index("preview")
            prev_layer = self._viewer.layers[preview_id]
            self._viewer.layers.selection.select_only(prev_layer)
        except ValueError:  # there is no preview layer so nothing to move
            show_info("Preview was never activated.")

    def _calc_manual(self):
        # get layers
        if self.grains_connector.active_grain_binding is not None:
            curr_bind = self.grains_connector.active_grain_binding
        else:
            show_warning("Please, select an active grain.")
            return
        roi_layer = curr_bind.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE]
        track_points_layer = curr_bind.layers_dict[LayerRole.TRACK_POINTS_INTERACTIVE]
        if track_points_layer is None:
            raise ValueError("Track points layer is not stated.")

        # get layers data
        track_points_list = track_points_layer.data
        if track_points_list.size == 0:
            self._density_output.value = 0
            self._tracks_num_output.value = 0
            self._area_output.value = 0
            return

        if not self._swap_chb.value:
            right_layer = curr_bind.layers_dict[LayerRole.TRANSM_SURFACE_IMAGE]
        else:
            right_layer = curr_bind.layers_dict[LayerRole.REFL_SURFACE_IMAGE]

        if right_layer is not None:
            shape = right_layer.data.shape[:2]
            target_world_to_data = right_layer.world_to_data
        else:
            raise ValueError("There is no tracks image.")
        # check whether point in roi
        roi_masks, areas = shapes_to_mask_and_area(
            roi_layer, shape, target_world_to_data
        )

        points_mask = points_to_mask(track_points_layer, shape, target_world_to_data)

        # prepare objective scale
        px_per_um = 1 / curr_bind.grain.images_scale

        calc_result = self._calculations_service.process_calc_request(
            CalculationRequest(
                roi_mask=roi_masks,
                px_per_um=px_per_um,
                area_px=areas,
                tracks_map=points_mask,
            )
        )
        assigned_grain = self.grains_connector.write_calc_result(curr_bind, calc_result)

        self._density_output.value = assigned_grain.track_densities
        self._tracks_num_output.value = assigned_grain.track_counts
        self._area_output.value = assigned_grain.roi_area

    # Data I\O
    def _save_grain_data(self):
        # TODO: make thread for saving to file system
        self._save_current_buton.enabled = False
        try:
            if self.grains_connector.active_grain_binding is not None:
                curr_bind = self.grains_connector.active_grain_binding
            else:
                show_warning("Please, select an active grain.")
                return

            dir_path = Path(self._config_service.settings.sample_dir).resolve()
            curr_grain = curr_bind.grain
            grain_number = curr_grain.number

            grain_source_path, version = check_grain_exists(
                grain_number,
                dir_path / "source_data" / ("GRAIN_" + str(grain_number)),
            )
            if grain_source_path is not None and version is not None:
                save_source_data(
                    self.grains_connector.gen_layers_tuple_to_save(curr_bind),
                    grain_source_path,
                )
                roi_areas = curr_grain.roi_area
                track_counts = curr_grain.track_counts
                densities = curr_grain.track_densities
                dpars = tuple(dpar.length for dpar in curr_grain.dpar_tuple)
                if len(roi_areas) > 2:
                    show_warning("No more then 2 ROI is supported for saving.")
                    return
                elif len(roi_areas) == 0:
                    show_warning("There is no ROI data to save.")
                    return
                else:
                    data_to_save = SaveCalcData(
                        grain_number=grain_number,
                        version=version,
                        tracks=track_counts,
                        areas=roi_areas,
                        densities=densities,
                        dpars_lengths=dpars,
                    )

                self._res_tbl_wndw.model.add_row(data_to_save)
                uppend_result_table(
                    data_to_save,
                    dir_path / "results.csv",
                )
                screenshots = self.grains_connector.make_screenshots()
                save_screenshots(
                    screenshots, dir_path / "screenshots", grain_number, version, ".jpg"
                )
            else:
                show_info("Grain saving cancelled. Data was not saved.")
        finally:
            self._save_current_buton.enabled = True

    def _load_files(self, paths: tuple[Path, ...]):
        paths_set = set(paths)

        for path in paths:
            if path.suffix != ".toml":
                config_filename = f"{path.stem}_meta.toml"
                settings_path = path.with_name(config_filename)
                if settings_path in paths_set:
                    from tomllib import load

                    with open(settings_path, "rb") as f:
                        meta_dict = load(f)
                else:
                    meta_dict = {}
                try:
                    self._viewer.open(path, **meta_dict)
                except Exception as e:
                    show_warning(f"Error: {e}")

    # Working with image stacks
    def _stack_imgs(self):
        try:
            imgs_list = self._viewer.layers["stack"].data
        except KeyError:
            show_error("Image stack is not captured.")
        stack = self._focus_stacking_service.focus_stack(imgs_list)
        scale = self.get_scale()
        self._viewer.add_image(
            stack,
            name="stacked",
            units="micrometer",
            scale=(
                scale,
                scale,
            ),
        )

    def on_mda_frame(self, img):
        self._frame_buffer.append(img)

    def on_mda_finished(self):
        from numpy import asarray

        scale = self.get_scale()
        self._viewer.add_image(
            asarray(self._frame_buffer),
            multiscale=False,
            name="stack",
            units="micrometer",
            scale=(
                scale,
                scale,
            ),
        )
        self._frame_buffer.clear()
        if self._pos_before_mda.x is not None and self._pos_before_mda.y is not None:
            self._mmc.setXYPosition(self._pos_before_mda.x, self._pos_before_mda.y)
        else:
            show_warning("Saved x or y position is None")
        if self._pos_before_mda.z is not None:
            self._mmc.setZPosition(self._pos_before_mda.z)
        else:
            show_warning("Saved z position is None")

    def _capture_z_stack(self):
        self._pos_before_mda = Position(
            x=self._mmc.getXPosition(),
            y=self._mmc.getYPosition(),
            z=self._mmc.getZPosition(),
        )
        mda_sequence = MDASequence(
            z_plan=ZAboveBelow(go_up=True, above=3.0, below=0.0, step=0.3),
            stage_positions=[self._pos_before_mda],
        )
        self._mmc.run_mda(mda_sequence)
