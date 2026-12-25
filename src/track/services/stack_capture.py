from pymmcore_plus import CMMCorePlus
from useq import MDASequence, ZAboveBelow, Position
from numpy import asarray
import numpy as np


class StackMaker:
    def __init__(self, mmc_core: CMMCorePlus) -> None:
        self._mmc = mmc_core
        try:
            self._mmc.mda.events.sequenceStarted.disconnect()
            self._mmc.mda.events.sequenceFinished.disconnect()
            self._mmc.mda.events.frameReady.disconnect()
        except TypeError:
            # MDA event wasnt connected to anything
            pass
        self._mmc.mda.events.sequenceStarted.connect(self.on_mda_started)
        self._mmc.mda.events.frameReady.connect(self.on_mda_frame)
        self._mmc.mda.events.sequenceFinished.connect(self.on_mda_finished)

        self._stack = None
        self._frame_idx = 0
        self._pos_before_mda: Position = Position(
            x=self._mmc.getXPosition(),
            y=self._mmc.getYPosition(),
            z=self._mmc.getZPosition(),
        )

    def on_mda_started(self, sequence):
        n_frames = len(list(sequence))
        h = self._mmc.getImageHeight()
        w = self._mmc.getImageWidth()

        dtype = np.uint16 if self._mmc.getImageBitDepth() > 8 else np.uint8

        self._stack = np.empty((n_frames, h, w), dtype=dtype)
        self._frame_idx = 0

    def on_mda_frame(self, img):
        if self._stack is not None and self._frame_idx < len(self._stack):
            self._stack[self._frame_idx] = img
            self._frame_idx += 1

    def on_mda_finished(self):
        res_stack = self._stack
        self._stack = None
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
