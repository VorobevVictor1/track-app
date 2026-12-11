from dataclasses import InitVar, dataclass, field
import warnings
from numpy import empty, float32
from numpy.typing import NDArray
from enum import StrEnum, Enum, auto
from typing import NamedTuple
from napari.utils.transforms import Affine


# data needed for segmentation process
@dataclass(frozen=True)
class OutputTranforms2D:
    affine_matrix: NDArray[...] | Affine
    scale: tuple[float, float]
    translate: tuple[float, float]


@dataclass(frozen=True)
class SegmentationImageData:
    reflected_img: NDArray[...]
    transmitted_img: NDArray[...]
    output_layer_name: str
    transforms: OutputTranforms2D
    roi_mask: NDArray[...] | None = None


@dataclass(frozen=True)
class SegmentationRequestClassic:
    segmentation_image_data: SegmentationImageData
    sigma: float = 25.0
    gray_level: int = 128


@dataclass(frozen=True)
class SegmentationRequestNN:
    segmentation_image_data: SegmentationImageData
    logit_thresh: float = 0.0


# result of segmentation process
@dataclass(frozen=True)
class SegmentationResult:
    labels: NDArray[...]


class ROIShapeTypes(StrEnum):
    POLYGON = "polygon"
    RECTANGLE = "rectangle"
    ELLIPSE = "ellipse"


class ROIType(Enum):
    INCLUDE = 1
    EXCLUDE = -1


class ROI(NamedTuple):
    vertices: NDArray[float32]
    shape_type: str
    roi_type: ROIType = ROIType.INCLUDE


class LengthType(Enum):
    DPAR = auto()
    TRACK = auto()


class Dpar(NamedTuple):
    vertices: NDArray[float32]
    length: float
    length_type: LengthType = LengthType.DPAR


class TrackType(StrEnum):
    TINT = "T"
    TINCLE = "C"


class Track(NamedTuple):
    vertices: NDArray[float32]
    length: float
    c_axis_angle: float
    track_type: TrackType
    length_type: LengthType = LengthType.TRACK


@dataclass
class CalculationRequest:
    roi_mask: NDArray[...] | None
    px_per_um: float
    area_px: list[float]
    tracks_map: NDArray[...] = field(default_factory=lambda: empty(0))


@dataclass(frozen=True)
class CalculationResult:
    num_of_tracks: tuple[int, ...]
    area_um: tuple[float, ...]
    tracks_density: tuple[float, ...]

    def __post_init__(self):
        if not (
            len(self.num_of_tracks) == len(self.area_um) == len(self.tracks_density)
        ):
            raise ValueError(
                f"Tuples must have equal size: "
                f"{len(self.num_of_tracks)}, {len(self.area_um)}, {len(self.tracks_density)}"
            )


# TODO: add integration with pymmcore_plus so objective types are not hardcoded
# objectives magnifications for my microscope
class Objective(StrEnum):
    X5 = "X5"
    X10 = "X10"
    X20 = "X20"
    X50 = "X50"
    X100 = "X100"


# @dataclass(frozen=True)
# class SaveCalcData():
#     grain_number: int
#     num_of_tracks_circ: int
#     area_circ: float
#     density_circ_um: float
#     density_circ_cm: float
#     num_of_tracks_poly: int
#     area_poly: float
#     density_poly_um: float
#     density_poly_cm: float
#     dpars_lengths: tuple[float, ...]


@dataclass(frozen=True)
class SaveCalcData:
    # fields to save
    grain_number: int

    num_of_tracks_circ: int = field(init=False)
    area_circ: float = field(init=False)
    density_circ_um: float = field(init=False)
    density_circ_cm: int = field(init=False)

    num_of_tracks_poly: int = field(init=False)
    area_poly: float = field(init=False)
    density_poly_um: float = field(init=False)
    density_poly_cm: int = field(init=False)

    dpar_1: float | None = field(init=False)
    dpar_2: float | None = field(init=False)
    dpar_3: float | None = field(init=False)
    dpar_mean: float | None = field(init=False)

    # 2. Init tuples
    tracks: InitVar[tuple[int, ...]]
    areas: InitVar[tuple[float, ...]]
    densities: InitVar[tuple[float, ...]]
    dpars_lengths: InitVar[tuple[float, ...]]

    def __post_init__(self, tracks, areas, densities, dpars_lengths):

        if not (len(tracks) == len(areas) == len(densities)):
            raise ValueError(
                f"Number of values for track ({len(tracks)}), areas ({len(areas)})"
                f"and densities ({len(densities)}) must be the same"
            )

        def unpack_pair(seq: tuple, name: str):
            if len(seq) == 1:
                return seq[0], seq[0]
            if len(seq) == 2:
                return seq[0], seq[1]
            raise ValueError(
                f"Tuple '{name}' must have 1 or 2 values, got instead: {len(seq)}"
            )

        # Track counts, areas and densities unpacking
        t_circ, t_poly = unpack_pair(tracks, "tracks")
        a_circ, a_poly = unpack_pair(areas, "areas")
        d_circ_um, d_poly_um = unpack_pair(densities, "densities")

        # um^-2 to cm^-2
        d_circ_cm = int(round(d_circ_um * 1e8, -3))
        d_poly_cm = int(round(d_poly_um * 1e8, -3))

        # Unpacking dpars from dpars_lengths
        if len(dpars_lengths) > 3:
            warnings.warn(
                f"For dpars_lengths received {len(dpars_lengths)} items (maximum is 3). Extra"
                " values were discarded.",
                UserWarning,
                stacklevel=2,
            )

        valid_dpars = list(dpars_lengths[:3])
        dpar_mean = (
            round(sum(valid_dpars) / len(valid_dpars), 2) if valid_dpars else None
        )
        padded_dpars = (valid_dpars + [None, None, None])[:3]
        dpars_to_save = [
            round(dpar, 2) if dpar is not None else None for dpar in padded_dpars
        ]

        # dataclass fields assignmnent
        object.__setattr__(self, "num_of_tracks_circ", t_circ)
        object.__setattr__(self, "area_circ", a_circ)
        object.__setattr__(self, "density_circ_um", d_circ_um)
        object.__setattr__(self, "density_circ_cm", d_circ_cm)

        object.__setattr__(self, "num_of_tracks_poly", t_poly)
        object.__setattr__(self, "area_poly", a_poly)
        object.__setattr__(self, "density_poly_um", d_poly_um)
        object.__setattr__(self, "density_poly_cm", d_poly_cm)

        object.__setattr__(self, "dpar_1", dpars_to_save[0])
        object.__setattr__(self, "dpar_2", dpars_to_save[1])
        object.__setattr__(self, "dpar_3", dpars_to_save[2])
        object.__setattr__(self, "dpar_mean", dpar_mean)
