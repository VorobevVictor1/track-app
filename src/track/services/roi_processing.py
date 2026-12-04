import numpy as np
from numpy.typing import NDArray
from src.track.data_model.data_models import ROI, ROIType
from collections.abc import Callable
from math import pi, sqrt
from cv2 import fillPoly, minAreaRect, ellipse, drawMarker, MARKER_SQUARE
from src.track.services.area_measurment import compute_include_areas
# thet`s where I got area funcs from
# from napari_builtins._measure_shapes import ellipse_area, polygon_area, rectangle_area

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import napari.layers


# def _polygon_area(vertices) -> float:
#     coords = np.asarray(vertices)
#     n, _dims = coords.shape

#     if n < 3:
#         return 0.0

#     area = 0.0

#     # use a reference vertex to make the polygon out of a "triangle fan"
#     ref = coords[0]
#     for i in range(1, n - 1):
#         u = coords[i] - ref
#         v = coords[i + 1] - ref
#         uu = np.dot(u, u)
#         vv = np.dot(v, v)
#         uv = np.dot(u, v)
#         cross_sq = uu * vv - uv**2
#         triangle_area = 0.5 * np.sqrt(max(cross_sq, 0))
#         area += triangle_area

#     return area


# def _rectangle_area(vertices) -> float:
#     return np.linalg.norm(vertices[1] - vertices[0]) * np.linalg.norm(
#         vertices[2] - vertices[1]
#     )


# def _ellipse_area(vertices) -> float:
#     return _rectangle_area(vertices) * np.pi / 4


# def measure_shape_area(shape_verticies: np.ndarray, shape_type: str) -> float:
#     float_vertices = shape_verticies
#     """calculates area of shapes"""
#     if shape_type == "polygon":
#         area = _polygon_area(float_vertices)
#     elif shape_type == "rectangle":
#         area = _rectangle_area(float_vertices)
#     elif shape_type == "ellipse":
#         area = _ellipse_area(float_vertices)
#     else:
#         raise ValueError("Unsupported ROI shape type")
#     return float(area)


def _polygon_to_mask(
    verticies: np.ndarray, where_to_draw: np.ndarray, color: int
) -> NDArray[np.uint8]:
    reshaped_vertices = np.rint(verticies.reshape((-1, 1, 2))).astype(
        np.int32, casting="same_value"
    )
    fillPoly(where_to_draw, [reshaped_vertices], color)
    return where_to_draw


def _ellipse_to_mask(
    verticies: np.ndarray, where_to_draw: np.ndarray, color: int
) -> NDArray[np.uint8]:
    box = minAreaRect(verticies.astype(dtype=np.float32, casting="same_kind"))
    ellipse(where_to_draw, box, color=color, thickness=-1)
    return where_to_draw


def shape_to_mask(
    shape_verticies: np.ndarray, shape_type: str, where_to_draw: np.ndarray, color: int
) -> NDArray[np.uint8]:
    if shape_type == "polygon" or shape_type == "rectangle":
        where_to_draw = _polygon_to_mask(shape_verticies, where_to_draw, color)
    elif shape_type == "ellipse":
        where_to_draw = _ellipse_to_mask(shape_verticies, where_to_draw, color)
    else:
        raise ValueError("Unsupported ROI shape type")
    return where_to_draw


def draw_roi_mask(roi_list: list[ROI], mask_shape: np.ndarray) -> NDArray[np.uint8]:
    include_masks_list: list[NDArray[np.uint8]] = []
    # Business rule: exclude mask mast be applied to every include mask
    exclude_mask = np.ones(mask_shape, dtype=np.uint8)

    for roi in roi_list:
        if roi.roi_type == ROIType.INCLUDE:
            include_masks_list.append(np.zeros(mask_shape, dtype=np.uint8))
            include_masks_list[-1] = shape_to_mask(
                shape_verticies=np.flip(roi.vertices, 1),
                shape_type=roi.shape_type,
                where_to_draw=include_masks_list[-1],
                color=1,
            )
        elif roi.roi_type == ROIType.EXCLUDE:
            exclude_mask = shape_to_mask(
                shape_verticies=np.flip(roi.vertices, 1),
                shape_type=roi.shape_type,
                where_to_draw=exclude_mask,
                color=0,
            )
        else:
            raise ValueError("Unsupported ROI type")

    include_masks_array: NDArray[np.uint8] = np.stack(include_masks_list)

    return include_masks_array & exclude_mask


def exctract_rois_data(shapes_layer, target_world_to_data: Callable) -> list[ROI]:
    """
    Returns rois vertices in target image data coordinates ready to draw, shape type and roi type(include or exclude)

    Args:
        shapes_layer (_type_): napari shapes layer

    Returns:
        list[ROI]: list with ROIs information
    """
    shapes_list = shapes_layer.data
    shape_types_list = shapes_layer.shape_type
    roi_type_list = shapes_layer.features["roi_type"]
    roi_list = []

    for shape, type, roi_type in zip(shapes_list, shape_types_list, roi_type_list):
        vertices_world = np.apply_along_axis(
            shapes_layer.data_to_world, axis=1, arr=shape
        )
        vertices_target_data = np.apply_along_axis(
            target_world_to_data, axis=1, arr=vertices_world
        )
        roi_list.append(
            ROI(
                vertices=vertices_target_data,
                shape_type=type,
                roi_type=roi_type
            )
        )
    return roi_list


def shapes_to_mask_and_area(
    shapes_layer: "napari.layers.Shapes",
    mask_shape: np.ndarray,
    target_world_to_data: Callable,
) -> tuple[NDArray[np.uint8] | None, list[float]]:
    if shapes_layer is None or shapes_layer.nshapes == 0:
        return None, [0.0]

    roi_list = exctract_rois_data(shapes_layer, target_world_to_data)
    masks: NDArray[np.uint8] = draw_roi_mask(roi_list, mask_shape)

    # we use vertices in target image data coordinates because we use those pixels size
    return masks, compute_include_areas(roi_list, 1024)


def points_to_mask(
    points_layer: "napari.layers.Points",
    mask_shape: np.ndarray,
    target_world_to_data: Callable,
) -> np.ndarray:
    mask = np.zeros(mask_shape, dtype=np.uint8)
    points_data = points_layer.data
    points_world = np.apply_along_axis(
        points_layer.data_to_world, axis=1, arr=points_data
    )
    points_target_data = np.apply_along_axis(
        target_world_to_data, axis=1, arr=points_world
    )
    points_rounded = np.rint(points_target_data)
    points_int = points_rounded.astype(dtype=np.int32, casting="same_value")
    # меняем порядок x и y для отрисовки через opencv
    for point in np.flip(points_int, 1):
        drawMarker(
            img=mask,
            position=point,
            color=1,
            markerType=MARKER_SQUARE,
            markerSize=1,
            thickness=1,  # Mask is a 1 pixel in the position of the point
        )
    return mask


def gen_circle_coords(square: float, scale: float) -> np.ndarray:
    """
    Generates the coordinates of the vertices of a square
    circumscribed around a circle of a given area

    Args:
        square (float): Circle area in um^2
        scale (float): scale factor in px/um

    Returns:
        np.ndarray: 2D vertices coordinates
    """
    diam_px = 2 * scale * sqrt(square / pi)
    coords = np.empty((4, 2), dtype=np.float32)
    coords[0] = [1.0, 1.0]  # up_left
    coords[1] = [1.0, 1.0 + diam_px]  # up_right
    coords[2] = [1.0 + diam_px, 1.0 + diam_px]  # down_right
    coords[3] = [1.0 + diam_px, 1.0]  # down_left
    return coords
