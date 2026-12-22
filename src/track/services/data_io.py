from cv2 import COLOR_RGB2BGR, cvtColor, imencode
from typing import TYPE_CHECKING
import csv
import numpy as np
import numpy.typing as npt
import tomli_w
import napari.layers
from src.track.data_model.data_models import SaveCalcData, ScreenshotType
from dataclasses import astuple

if TYPE_CHECKING:
    from pathlib import Path

HEADER = [
    "Grain",
    "Tracks\ncounted",
    "Area,\num^2",
    "Density,\n1/um^2",
    "Density,\n1/cm^2",
    "Tracks\ncounted",
    "Area,\num^2",
    "Density,\n1/um^2",
    "Density,\n1/cm^2",
    "Mean Dpar,\num",
    "Dpars,\num",
]


def save_img(data: "np.ndarray", path: "Path", extension: str):
    res, buffer = imencode(extension, data)
    if res:
        with open(path, "wb") as f:
            f.write(buffer)
    else:
        raise Exception("Unable to save image")


def gen_base_meta_dict(layer: napari.layers.Layer) -> dict:
    name = layer.name
    affine = layer.affine.affine_matrix.tolist()
    scale = layer.scale.tolist()
    translate = layer.translate.tolist()
    opacity = layer.opacity
    blending = layer.blending
    projection_mode = layer.projection_mode
    layer_type = layer._type_string
    return {
        "name": name,
        "affine": affine,
        "scale": scale,
        "translate": translate,
        "opacity": opacity,
        "blending": blending,
        "projection_mode": projection_mode,
        "layer_type": layer_type,
    }


def save_layer_with_img(
    layer: napari.layers.Image | napari.layers.Labels, source_dir_path: "Path"
):
    meta_dict = gen_base_meta_dict(layer)
    layer_data = np.asarray(layer.data)
    file_ext = ".png"
    path = source_dir_path / (meta_dict["name"] + file_ext)
    if isinstance(layer, napari.layers.Image):
        data = cvtColor(layer_data, COLOR_RGB2BGR)
    else:
        data = layer_data.astype(np.uint8)
    save_img(data, path, file_ext)

    with open(source_dir_path / (meta_dict["name"] + "_meta.toml"), "wb") as f:
        tomli_w.dump(meta_dict, f)


def save_layer_with_shapes(layer: napari.layers.Shapes, source_dir_path: "Path"):
    meta_dict = gen_base_meta_dict(layer)
    meta_dict["face_color"] = layer.face_color.tolist()
    meta_dict["edge_color"] = layer.edge_color.tolist()
    meta_dict["edge_width"] = [
        float(value) for value in layer.edge_width
    ]  # in napari 0.9.2 actually it is a list of ints. And sometimes even np.int64
    path = source_dir_path / (meta_dict["name"] + ".csv")
    layer.save(str(path))

    with open(source_dir_path / (meta_dict["name"] + "_meta.toml"), "wb") as f:
        tomli_w.dump(meta_dict, f)


def save_layer_with_points(layer: napari.layers.Points, source_dir_path: "Path"):
    meta_dict = gen_base_meta_dict(layer)
    meta_dict["face_color"] = layer.face_color.tolist()
    meta_dict["border_color"] = layer.border_color.tolist()
    meta_dict["size"] = layer.size.tolist()
    meta_dict["symbol"] = layer.symbol.tolist()

    path = source_dir_path / (meta_dict["name"] + ".csv")
    layer.save(str(path))

    with open(source_dir_path / (meta_dict["name"] + "_meta.toml"), "wb") as f:
        tomli_w.dump(meta_dict, f)


def save_source_data(
    layers_tuple: tuple["napari.layers.Layer", ...], source_dir_path: "Path"
):
    if not source_dir_path.exists():
        source_dir_path.mkdir()
    for layer in layers_tuple:
        if isinstance(layer, napari.layers.Image) or isinstance(
            layer, napari.layers.Labels
        ):
            save_layer_with_img(layer, source_dir_path)
        elif isinstance(layer, napari.layers.Shapes):
            save_layer_with_shapes(layer, source_dir_path)
        elif isinstance(layer, napari.layers.Points):
            save_layer_with_points(layer, source_dir_path)


def format_for_excel(row_data: SaveCalcData) -> list:
    row_tuple = astuple(row_data)
    formatted = []
    for val in row_tuple:
        if isinstance(val, float):
            # Change dot to comma so excel doesnt think that this is a date
            formatted.append(str(val).replace(".", ","))
        elif isinstance(val, tuple):
            formatted.append("; ".join(str(x).replace(".", ",") for x in val))
        else:
            formatted.append(val)
    return formatted


def uppend_result_table(data: SaveCalcData, table_path: "Path"):
    data_to_write = format_for_excel(data)
    if not table_path.is_file():
        with open(table_path, "w", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(HEADER)
            writer.writerow(data_to_write)
    else:
        with open(table_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(data_to_write)


def read_result_table(table_path: "Path") -> list[list[str]]:
    table = []
    if table_path.is_file():
        with open(table_path, "r", newline="") as f:
            reader = csv.reader(f, delimiter=";")
            try:
                for row in reader:
                    table.append(row)
            except csv.Error as e:
                e.add_note(f"file {table_path}, line {reader.line_num}")
                raise e
    else:
        table.append(HEADER)
    return table


def save_screenshots(
    screenshot_dict: dict[str, npt.NDArray[np.uint8]],
    screenshots_dir: "Path",
    grain_number: int,
    version: int,
    extension: str = ".jpg",
):
    screenshot_path = (
        screenshots_dir / (f"{grain_number}_tracks{extension}")
        if version == 0
        else screenshots_dir / (f"{grain_number}_{version}_tracks{extension}")
    )
    save_img(
        cvtColor(screenshot_dict[ScreenshotType.W_TRACKS_WT_L], COLOR_RGB2BGR),
        screenshot_path,
        extension,
    )
    screenshot_path = (
        screenshots_dir / (f"{grain_number}_no_tracks{extension}")
        if version == 0
        else screenshots_dir / (f"{grain_number}_{version}_no_tracks{extension}")
    )
    save_img(
        cvtColor(screenshot_dict[ScreenshotType.WT_TRACKS_WT_L], COLOR_RGB2BGR),
        screenshot_path,
        extension,
    )
    screenshot_path = (
        screenshots_dir / (f"{grain_number}_lengths{extension}")
        if version == 0
        else screenshots_dir / (f"{grain_number}_{version}_lengths{extension}")
    )
    save_img(
        cvtColor(screenshot_dict[ScreenshotType.W_LENGTHS_WT_T], COLOR_RGB2BGR),
        screenshot_path,
        extension,
    )
