from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import napari
    import napari.layers
import numpy as np
from napari.utils.transforms import Affine
from src.track.data_model.data_models import OutputTranforms2D


class NapariLayersService:
    def __init__(self, viewer: "napari.Viewer") -> None:
        self._viewer = viewer

    @staticmethod
    def calc_layer_translation(layer: "napari.layers.Image") -> np.ndarray:
        """Calculates new translation values for some layer based on given layer shape"""
        if layer is not None:
            current_translation = np.array(layer.translate)
            # check whether 2d and rgb
            if layer.ndim == 2 and layer.rgb:
                current_translation[-1] = (
                    layer.data.shape[  # in napari axes order is inverted
                        -2  # last axis is 3 for 3 rgb channnels
                    ]  # translate layers for the width of camera image
                )
            elif layer.ndim == 2 and not layer.rgb:
                current_translation[-1] = layer.data.shape[-1]
            else:
                raise ValueError("Currently only 2D images supported")
            return current_translation * layer.scale

    @staticmethod
    def align_layers(
        left_layer: "napari.layers.Layer",
        right_layer: "napari.layers.Layer",
        other_layers: list["napari.layers.Layer | None"],
        translation: np.ndarray,
    ) -> None:
        left_layer.affine = Affine(translate=np.zeros_like(translation))
        right_layer.affine = Affine(translate=translation)
        for layer in other_layers:
            if layer is not None:
                layer.affine = Affine(translate=translation)

    def upsert_labels(
        self, data: np.ndarray, name: str, output_transforms: OutputTranforms2D
    ) -> "napari.layers.Layer":
        try:
            layer = self._viewer.layers[name]
            layer.data = data
        except KeyError:
            layer = self._viewer.add_labels(data, name=name, units="micrometer")

        layer.translate = output_transforms.translate
        layer.affine = output_transforms.affine_matrix
        layer.scale = output_transforms.scale
        return layer

    @staticmethod
    def align_ghosting_layer(
        ghosting_layer: "napari.layers.Shapes | napari.layers.Points",
        interactive_layer: "napari.layers.Shapes | napari.layers.Points",
        reference_layer: "napari.layers.Image",
    ) -> None:

        if not isinstance(ghosting_layer, type(interactive_layer)):
            err = (
                "Ghosting and interactive layers must have same types."
                f"Got instead: interactive {type(interactive_layer)}, ghosting {type(ghosting_layer)}."
            )
            raise ValueError(err)

        translation = -NapariLayersService.calc_layer_translation(reference_layer)
        source_affine = interactive_layer.affine
        ghosting_layer.affine = Affine(translate=translation).compose(source_affine)
