from src.track.data_model.grain_cls import Grain
from src.track.data_model.data_models import (
    ROI,
    ROIType,
    ROIShapeTypes,
    CalculationResult,
    LengthType,
    Dpar,
    ScreenshotType,
)
from src.track.services.layers import NapariLayersService
import numpy.typing as npt
import numpy as np
from napari.layers import LayerLock

from typing import TYPE_CHECKING
from functools import partial
from dataclasses import dataclass, field
from enum import StrEnum

if TYPE_CHECKING:
    from napari import Viewer
    from napari.layers import Layer


class LayerRole(StrEnum):
    REFL_SURFACE_IMAGE = "refl_surface_image"
    TRANSM_SURFACE_IMAGE = "transm_surface_image"
    TRACK_PITS_LABELS = "track_pits_mask"
    ROI_SHAPES_INTERACTIVE = "roi_list"
    ROI_SHAPES_GHOSTING = "roi_list ghosting"
    TRACK_POINTS_INTERACTIVE = "track_points_array"
    TRACK_POINTS_GHOSTING = "track_points_array ghosting"
    TRANSM_STACK_IMAGES = "transm_stack"
    REFL_EDF_IMAGE = "refl_edf"
    TRANSM_EDF_IMAGE = "transm_edf"
    LENGTHS_SHAPES = "lengths"


@dataclass
class GrainBinding:
    grain: Grain
    layers_dict: dict[LayerRole, "Layer"] = field(default_factory=dict)


def convert_shapes_to_ROI(
    shape_vertices: list[npt.NDArray[np.float32]],
    shape_types: list[str],
    roi_types: list[ROIType],
) -> list[ROI]:
    roi_list = []

    for shape, sh_type, r_type in zip(shape_vertices, shape_types, roi_types):
        if sh_type in ROIShapeTypes:
            roi_list.append(ROI(vertices=shape, shape_type=sh_type, roi_type=r_type))
    return roi_list


def convert_lengths_to_Dpar(
    verticies: list[npt.NDArray[np.float32]],
    types: list[LengthType],
    lengths: list[float],
) -> list[Dpar]:
    return [
        Dpar(vert, length, l_type)
        for vert, l_type, length in zip(verticies, types, lengths)
    ]


class NapariGrainConnector:
    ROLES_TO_SAVE = set(
        (
            LayerRole.REFL_SURFACE_IMAGE,
            LayerRole.TRANSM_SURFACE_IMAGE,
            LayerRole.ROI_SHAPES_INTERACTIVE,
            LayerRole.TRACK_POINTS_INTERACTIVE,
            LayerRole.TRACK_PITS_LABELS,
            LayerRole.LENGTHS_SHAPES,
        )
    )
    ROLES_TO_SCREENSHOT_WITH_TRACKS = set(
        (
            LayerRole.REFL_SURFACE_IMAGE,
            LayerRole.TRANSM_SURFACE_IMAGE,
            LayerRole.ROI_SHAPES_INTERACTIVE,
            LayerRole.ROI_SHAPES_GHOSTING,
            LayerRole.TRACK_POINTS_INTERACTIVE,
            LayerRole.TRACK_POINTS_GHOSTING,
        )
    )
    ROLES_TO_SCREENSHOT_WITHOUT_TRACKS = set(
        (
            LayerRole.REFL_SURFACE_IMAGE,
            LayerRole.TRANSM_SURFACE_IMAGE,
            LayerRole.ROI_SHAPES_INTERACTIVE,
            LayerRole.ROI_SHAPES_GHOSTING,
        )
    )
    ROLES_TO_SCREENSHOT_WITH_LENGTHS = set(
        (
            LayerRole.REFL_SURFACE_IMAGE,
            LayerRole.TRANSM_SURFACE_IMAGE,
            LayerRole.ROI_SHAPES_INTERACTIVE,
            LayerRole.ROI_SHAPES_GHOSTING,
            LayerRole.LENGTHS_SHAPES,
        )
    )
    ROLES_TO_SEEK = set(
        (
            LayerRole.REFL_SURFACE_IMAGE,
            LayerRole.TRANSM_SURFACE_IMAGE,
            LayerRole.TRANSM_STACK_IMAGES,
            LayerRole.REFL_EDF_IMAGE,
            LayerRole.TRANSM_EDF_IMAGE,
        )
    )

    def __init__(self, viewer: "Viewer") -> None:
        self._viewer = viewer
        self._bindings_dict: dict[int, GrainBinding] = {}
        self.active_grain_binding: GrainBinding | None = None

    def create_grain_binding(self, grain: Grain, units: str) -> GrainBinding:
        if grain.number in self._bindings_dict:
            raise ValueError(f"Grain {grain.number} already exists.")
        binding = GrainBinding(grain)

        scale = grain.images_scale
        binding = self._add_images(binding, scale, units)
        binding = self._add_points(binding, scale, units)
        binding = self._add_shapes(binding, scale, units)
        binding = self._add_lengths(binding, scale, units)

        self._align_ghosting_layers(binding)

        self._bindings_dict[grain.number] = binding

        return binding

    def _add_images(
        self, binding: GrainBinding, scale: float, units: str
    ) -> GrainBinding:
        for role in (LayerRole.TRANSM_SURFACE_IMAGE, LayerRole.REFL_SURFACE_IMAGE):
            layer = self._viewer.add_image(
                data=getattr(binding.grain, role),
                rgb=True,
                units=units,
                name=f"{binding.grain.number} {role}",
                scale=(scale, scale),
            )
            # should always be true because we add only 1 image
            if not isinstance(layer, list):
                layer.editable = False
                layer.locked = LayerLock.DELETION
                binding.layers_dict[role] = layer

        return binding

    def _add_points(
        self, binding: GrainBinding, scale: float, units: str
    ) -> GrainBinding:
        def points_text_update_cb(event):
            curr_features = event.source.features
            num_of_points = len(event.source.data)
            new_features = np.arange(1, num_of_points + 1)
            curr_features["number"] = new_features
            event.source.features = curr_features
            event.source.refresh_text()

        features_p = {"number": []}
        size = 30 * scale
        text_p = {
            "string": "{number}",
            "size": size,
            "color": "red",
            "anchor": "upper_right",
            "translation": [0, 60],
            "scaling": True,
        }
        for role in (
            LayerRole.TRACK_POINTS_INTERACTIVE,
            LayerRole.TRACK_POINTS_GHOSTING,
        ):
            layer = self._viewer.add_points(
                data=getattr(binding.grain, role.split(" ")[0]),
                units=units,
                name=f"{binding.grain.number} {role}",
                scale=(scale, scale),
                size=30,
                face_color="red",
                border_color="red",
                symbol="cross_lines",
                text=text_p,
                features=features_p,
            )
            layer.events.data.connect(points_text_update_cb)
            layer.locked = LayerLock.DELETION
            binding.layers_dict[role] = layer
            if role == LayerRole.TRACK_POINTS_GHOSTING:
                layer.editable = False

        def _on_points(event):
            binding.grain.track_points_array = event.source.data
            binding.layers_dict[
                LayerRole.TRACK_POINTS_GHOSTING
            ].data = event.source.data

        def _on_visible(event):
            binding.layers_dict[
                LayerRole.TRACK_POINTS_GHOSTING
            ].visible = event.source.visible

        binding.layers_dict[LayerRole.TRACK_POINTS_INTERACTIVE].events.data.connect(
            _on_points
        )
        binding.layers_dict[LayerRole.TRACK_POINTS_INTERACTIVE].events.visible.connect(
            _on_visible
        )
        return binding

    def _add_shapes(
        self, binding: GrainBinding, scale: float, units: str
    ) -> GrainBinding:
        layer_int = self._viewer.add_shapes(
            units=units,
            name=f"{binding.grain.number} {LayerRole.ROI_SHAPES_INTERACTIVE}",
            scale=(scale, scale),
            edge_color="roi_type",
            edge_color_cycle=["red", "blue"],
            edge_width=5,
            face_color="#ffffff00",
            features={"roi_type": np.empty(0, dtype=ROIType)},
            feature_defaults={"roi_type": ROIType.INCLUDE},
        )
        layer_int.locked = LayerLock.DELETION
        binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE] = layer_int
        # TODO: add roi to shapes convertation and data assignment
        layer_gh = self._viewer.add_shapes(
            units=units,
            name=f"{binding.grain.number} {LayerRole.ROI_SHAPES_GHOSTING}",
            scale=(scale, scale),
            edge_color="#1efd01ff",
            edge_width=5,
            face_color="#ffffff00",
        )
        layer_gh.locked = LayerLock.DELETION
        binding.layers_dict[LayerRole.ROI_SHAPES_GHOSTING] = layer_gh
        layer_gh.editable = False

        def _on_data(event):
            r_types = event.source.features["roi_type"]
            binding.grain.roi_list = convert_shapes_to_ROI(
                event.source.data, event.source.shape_type, r_types
            )
            binding.layers_dict[LayerRole.ROI_SHAPES_GHOSTING].remove(
                list(range(binding.layers_dict[LayerRole.ROI_SHAPES_GHOSTING].nshapes))
            )
            binding.layers_dict[LayerRole.ROI_SHAPES_GHOSTING].add(
                event.source.data,
                shape_type=event.source.shape_type,
                edge_width=event.source.edge_width,
                edge_color=event.source.edge_color,
                face_color=event.source.face_color,
            )

        def _on_color(event):
            binding.layers_dict[
                LayerRole.ROI_SHAPES_GHOSTING
            ].edge_color = event.source.edge_color

        def _on_visible(event):
            binding.layers_dict[
                LayerRole.ROI_SHAPES_GHOSTING
            ].visible = event.source.visible

        binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE].events.data.connect(
            _on_data
        )
        binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE].events.edge_color.connect(
            _on_color
        )
        binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE].events.visible.connect(
            _on_visible
        )
        return binding

    def _add_lengths(
        self, binding: GrainBinding, scale: float, units: str
    ) -> GrainBinding:
        def lengths_text_update_cb(event):
            layer = event.source
            if len(layer.data) == 0:
                return

            lengths = [
                float(scale * np.linalg.vector_norm(segment[0] - segment[1]))
                for segment in layer.data
            ]

            if not np.allclose(layer.features["length"].to_numpy(), lengths):
                curr_features = layer.features
                curr_features["length"] = lengths
                layer.fearutes = curr_features
                layer.refresh_text()

        features_l = {"length": [], "length_type": np.empty(0, dtype=LengthType)}
        size = 30 * scale
        text_l = {
            "string": "{length:.2f}",
            "size": size,
            "color": "red",
            "anchor": "center",
            "translation": [-60, 60],
            "scaling": True,
        }
        layer = self._viewer.add_shapes(
            data=binding.grain.dpar_tuple,
            units=units,
            name=f"{binding.grain.number} {LayerRole.LENGTHS_SHAPES}",
            scale=(scale, scale),
            edge_color="length_type",
            edge_color_cycle=["#1efd01ff"],
            edge_width=5,
            face_color="#ffffff00",
            features=features_l,
            text=text_l,
            feature_defaults={"length_type": LengthType.DPAR, "length": 0.0},
        )
        layer.locked = LayerLock.DELETION

        def _on_dpars(event):
            types = event.source.features["length_type"]
            lengths = event.source.features["length"]
            data = event.source.data
            binding.grain.dpar_tuple = tuple(
                Dpar(vert, length, l_type)
                for vert, l_type, length in zip(data, types, lengths)
            )

        layer.events.data.connect(lengths_text_update_cb)
        layer.events.data.connect(_on_dpars)
        binding.layers_dict[LayerRole.LENGTHS_SHAPES] = layer

        return binding

    def _align_ghosting_layers(self, binding: GrainBinding) -> None:
        shapes_gh = binding.layers_dict[LayerRole.ROI_SHAPES_GHOSTING]
        shapes_intr = binding.layers_dict[LayerRole.ROI_SHAPES_INTERACTIVE]
        points_gh = binding.layers_dict[LayerRole.TRACK_POINTS_GHOSTING]
        points_intr = binding.layers_dict[LayerRole.TRACK_POINTS_INTERACTIVE]
        ref = binding.layers_dict[LayerRole.REFL_SURFACE_IMAGE]  # one of surface images

        align_shapes = partial(
            NapariLayersService.align_ghosting_layer, shapes_gh, shapes_intr, ref
        )
        align_points = partial(
            NapariLayersService.align_ghosting_layer, points_gh, points_intr, ref
        )

        align_shapes()
        align_points()
        # mayde should rewrite this to trigger only on mouse release
        shapes_intr.events.affine.connect(align_shapes)
        points_intr.events.affine.connect(align_points)

    def get_grain_binding(self, number: int) -> GrainBinding | None:
        if number in self._bindings_dict:
            return self._bindings_dict[number]
        else:
            return None

    def set_active_grain(self, number: int) -> None:
        # turn off prev layers
        if self.active_grain_binding is not None:
            for layer in self.active_grain_binding.layers_dict.values():
                layer.visible = False
        # turn on new layers
        self.active_grain_binding = self.get_grain_binding(number)
        if self.active_grain_binding is not None:
            l_dict = self.active_grain_binding.layers_dict
            for layer in l_dict.values():
                layer.visible = True

            try:
                preview_id = self._viewer.layers.index("preview")
                self.move_preview(l_dict, preview_id)
            except ValueError:  # there is no preview layer so nothing to move
                return
        self._viewer.fit_to_view(margin=0.01)

    def move_preview(
        self, active_layers_dict: dict[LayerRole, "Layer"], preview_id: int
    ) -> bool:
        id_for_preview = max(
            self._viewer.layers.index(active_layers_dict[role])
            for role in self.ROLES_TO_SEEK
            if role in active_layers_dict
        )
        return self._viewer.layers.move(preview_id, id_for_preview + 1)

    def remove(self, num: int) -> None:
        try:
            bind = self._bindings_dict.pop(num)
            for _ in range(len(bind.layers_dict)):
                self._viewer.layers.remove(bind.layers_dict.popitem()[1])
        except KeyError:
            raise ValueError(f"Object with number {num} is not found.")

    def gen_layers_tuple_to_save(
        self, grain_binding: GrainBinding
    ) -> tuple["Layer", ...]:
        layers_dict = grain_binding.layers_dict
        return tuple(layers_dict[k] for k in layers_dict.keys() & self.ROLES_TO_SAVE)

    @staticmethod
    def write_calc_result(
        grain_binding: GrainBinding, calc_result: CalculationResult
    ) -> Grain:
        grain = grain_binding.grain
        areas = calc_result.area_um
        track_counts = calc_result.num_of_tracks
        grain.assign_counting_results(areas, track_counts)
        return grain

    def make_screenshot(
        self, active_layers: tuple["Layer", ...]
    ) -> npt.NDArray[np.uint8]:
        for layer in self._viewer.layers:
            layer.visible = layer in active_layers
        return self._viewer.export_figure(path=None, scale_factor=0.5)

    def make_screenshots(self) -> dict[str, npt.NDArray[np.uint8]]:
        initial_vis_states = {}
        for layer in self._viewer.layers:
            initial_vis_states[layer] = layer.visible
        screenshots = {}
        if self.active_grain_binding is not None:
            active_l_dict = self.active_grain_binding.layers_dict
        else:
            raise ValueError("Active grain is not set.")
        screenshots[ScreenshotType.WT_TRACKS_WT_L] = self.make_screenshot(
            active_layers=tuple(
                active_l_dict[k]
                for k in active_l_dict.keys() & self.ROLES_TO_SCREENSHOT_WITHOUT_TRACKS
            )
        )
        screenshots[ScreenshotType.W_TRACKS_WT_L] = self.make_screenshot(
            active_layers=tuple(
                active_l_dict[k]
                for k in active_l_dict.keys() & self.ROLES_TO_SCREENSHOT_WITH_TRACKS
            )
        )
        screenshots[ScreenshotType.W_LENGTHS_WT_T] = self.make_screenshot(
            active_layers=tuple(
                active_l_dict[k]
                for k in active_l_dict.keys() & self.ROLES_TO_SCREENSHOT_WITH_LENGTHS
            )
        )
        for layer in self._viewer.layers:
            layer.visible = initial_vis_states[layer]
        initial_vis_states.clear()
        return screenshots
