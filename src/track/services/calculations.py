from src.track.data_model.data_models import CalculationRequest, CalculationResult
import numpy as np
from skimage.measure import label


class CalculationService:
    def process_calc_request(self, request: CalculationRequest) -> CalculationResult:
        num_of_tracks = self.tracks_calc(request.tracks_map, request.roi_mask)

        area_tuple = tuple(area / request.px_per_um**2 for area in request.area_px)

        density = self.density_calc(num_of_tracks, area_tuple)
        area_um_tuple = tuple(round(area, 2) for area in area_tuple)
        return CalculationResult(
            num_of_tracks=num_of_tracks, area_um=area_um_tuple, tracks_density=density
        )

    def density_calc(
        self, num_of_tracks_tuple: tuple[int, ...], area_tuple: tuple[float, ...]
    ) -> tuple[float, ...]:
        """Calculates tracks density"""
        if not (len(num_of_tracks_tuple) == len(area_tuple)):
            raise ValueError(
                f"Num of track and are tuples must have equal size: "
                f"{len(num_of_tracks_tuple)}, {len(area_tuple)}"
            )
        density_list = []
        for area, num_of_tracks in zip(area_tuple, num_of_tracks_tuple):
            if area != 0:
                density_list.append(round(num_of_tracks / area, 5))
            else:
                density_list.append(0)
        return tuple(density_list)

    def tracks_calc(
        self, tracks_labels: np.ndarray, roi_mask: np.ndarray | None
    ) -> tuple[int, ...]:
        """
        Counts number of tracks in ROI

        Args:
            tracks_labels (np.ndarray): tracks labeled array. background pixels = 0,
            tracks pixels are non zero positive values
            roi_mask (np.ndarray): binary roi mask pixels in roi = 1

        Returns:
            int: num of tracks (not tracks pixels) in ROI
        """
        if roi_mask is not None:
            tracks_in_roi = roi_mask & tracks_labels
            num_of_tracks = tuple(
                label(slice_mask, background=0, return_num=True, connectivity=2)[1]
                for slice_mask in tracks_in_roi
            )
        else:
            _, count = label(
                label_image=tracks_labels, background=0, return_num=True, connectivity=2
            )
            num_of_tracks = (count,)
        return num_of_tracks
