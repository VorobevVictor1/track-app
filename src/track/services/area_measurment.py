from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from shapely.geometry import Polygon

try:
    from shapely import unary_union, make_valid
except ImportError:
    from shapely.ops import unary_union
    from shapely.validation import make_valid
from src.track.data_model.data_models import ROI, ROIShapeTypes, ROIType

_EPS = 1e-12


# ----------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------

def _pts(vertices) -> np.ndarray:
    """
    Приводит вершины к массиву (N, 2), float64.
    Исходные координаты могут быть np.float32.
    """
    arr = np.asarray(vertices, dtype=np.float64)

    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 2)
    elif arr.ndim == 2:
        if arr.shape[1] >= 2:
            arr = arr[:, :2]
        else:
            arr = arr.reshape(-1, 2)
    else:
        arr = arr.reshape(-1, 2)

    return arr[np.isfinite(arr).all(axis=1)]


def _drop_closed_point(pts: np.ndarray) -> np.ndarray:
    """
    Удаляет последнюю точку, если она совпадает с первой.
    Это актуально для полигонов, где контур иногда замыкают явно.
    """
    if len(pts) > 1 and np.allclose(pts[0], pts[-1], rtol=0.0, atol=_EPS):
        return pts[:-1]
    return pts


def _order_rect(pts: np.ndarray) -> np.ndarray:
    """
    Упорядочивает 4 вершины прямоугольника по углу вокруг центра.
    Работает даже если вершины пришли не по порядку.
    """
    pts = _pts(pts)

    if len(pts) < 3:
        return pts

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])

    return pts[np.argsort(angles)]


def _shape_type(roi: ROI) -> ROIShapeTypes:
    """
    Аккуратно приводит shape_type к ROIShapeTypes.
    """
    st = roi.shape_type

    if isinstance(st, ROIShapeTypes):
        return st

    s = str(st)
    if "." in s:
        s = s.split(".")[-1]

    try:
        return ROIShapeTypes(s.lower())
    except ValueError:
        return ROIShapeTypes[s.upper()]


def _roi_type(roi: ROI) -> ROIType:
    """
    Аккуратно приводит roi_type к ROIType.
    """
    rt = roi.roi_type

    if isinstance(rt, ROIType):
        return rt

    try:
        return ROIType(int(rt))
    except Exception:
        s = str(rt)
        if "." in s:
            s = s.split(".")[-1]
        return ROIType[s.upper()]


# ----------------------------------------------------------------------
# Эллипс
# ----------------------------------------------------------------------

def _ellipse_params(pts: np.ndarray):
    """
    Возвращает параметры эллипса по 4 вершинам описанного прямоугольника.

    Возвращает:
        c     -- центр эллипса
        a, b  -- полуоси
        angle -- угол поворота первой полуоси, рад

    Если прямоугольник вырожденный, возвращает None.
    """
    pts = _order_rect(pts)

    if len(pts) < 4:
        return None

    p0, p1, p2, p3 = pts[:4]

    c = pts.mean(axis=0)

    # Смежные стороны прямоугольника из одной вершины
    v1 = p1 - p0
    v2 = p3 - p0

    a = 0.5 * float(np.linalg.norm(v1))
    b = 0.5 * float(np.linalg.norm(v2))
    angle = float(np.arctan2(v1[1], v1[0]))

    if a <= _EPS or b <= _EPS:
        return None

    return c, a, b, angle


def _ellipse_polygon(pts: np.ndarray, ellipse_points: int = 256) -> Polygon:
    """
    Аппроксимирует эллипс полигоном.

    ellipse_points -- число точек полигонального контура эллипса.
    Обычно 128/256/512 достаточно.
    """
    params = _ellipse_params(pts)

    if params is None:
        return Polygon()

    c, a, b, angle = params

    n = max(16, int(ellipse_points))
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    local = np.column_stack((
        a * np.cos(t),
        b * np.sin(t)
    ))

    ca, sa = np.cos(angle), np.sin(angle)
    rot = np.array(
        [
            [ca, -sa],
            [sa,  ca],
        ],
        dtype=np.float64,
    )

    poly_pts = c + local @ rot.T

    return Polygon(poly_pts)


# ----------------------------------------------------------------------
# Преобразование ROI -> Shapely geometry
# ----------------------------------------------------------------------

def roi_to_geometry(roi: ROI, ellipse_points: int = 256):
    """
    Преобразует ROI в Shapely-геометрию.
    """
    pts = _pts(roi.vertices)
    shape_type = _shape_type(roi)

    if shape_type == ROIShapeTypes.POLYGON:
        pts = _drop_closed_point(pts)

        if len(pts) < 3:
            geom = Polygon()
        else:
            geom = Polygon(pts)

    elif shape_type == ROIShapeTypes.RECTANGLE:
        if len(pts) < 3:
            geom = Polygon()
        else:
            geom = Polygon(_order_rect(pts))

    elif shape_type == ROIShapeTypes.ELLIPSE:
        geom = _ellipse_polygon(pts, ellipse_points)

    else:
        raise ValueError(f"Unsupported shape_type: {roi.shape_type!r}")

    if not geom.is_valid:
        geom = make_valid(geom)

    return geom


def _exact_area_if_possible(roi: ROI, geom) -> float:
    """
    Для эллипса без пересечений можно вернуть точную площадь πab,
    а не площадь полигональной аппроксимации.
    """
    if _shape_type(roi) == ROIShapeTypes.ELLIPSE:
        params = _ellipse_params(_pts(roi.vertices))

        if params is not None:
            _, a, b, _ = params
            return float(np.pi * a * b)

    return float(geom.area)


# ----------------------------------------------------------------------
# Основной расчёт
# ----------------------------------------------------------------------

def compute_include_areas(
    rois: Iterable[ROI],
    ellipse_points: int = 256,
    return_indices: bool = False,
):
    """
    Для каждой фигуры типа INCLUDE считает площадь после вычитания
    всех фигур типа EXCLUDE.

    Параметры:
        rois           -- список ваших ROI
        ellipse_points -- число точек для аппроксимации эллипса
        return_indices -- если True, вернёт (indices, areas),
                          где indices -- индексы в исходном списке

    Возврат:
        если return_indices == False:
            list[float]
            Площади только для INCLUDE-фигур, в порядке их следования
            среди INCLUDE в исходном списке.

        если return_indices == True:
            indices: list[int]
            areas:   list[float]
    """
    rois = list(rois)

    exclude_geoms = []

    for roi in rois:
        if _roi_type(roi) == ROIType.EXCLUDE:
            geom = roi_to_geometry(roi, ellipse_points)

            if not geom.is_empty:
                exclude_geoms.append(geom)

    if exclude_geoms:
        exclude_union = unary_union(exclude_geoms)
    else:
        exclude_union = Polygon()

    areas: list[float] = []
    indices: list[int] = []

    for i, roi in enumerate(rois):
        if _roi_type(roi) != ROIType.INCLUDE:
            continue

        geom = roi_to_geometry(roi, ellipse_points)

        if geom.is_empty:
            area = 0.0

        elif exclude_union.is_empty or not exclude_union.intersects(geom):
            area = _exact_area_if_possible(roi, geom)

        else:
            area = float(geom.difference(exclude_union).area)

        indices.append(i)
        areas.append(area)

    # if return_indices:
    #     return indices, areas

    return areas