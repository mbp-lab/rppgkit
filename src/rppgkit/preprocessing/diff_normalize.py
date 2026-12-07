"""Per-video DiffNormalized face frames and PPG label (e.g. PhysNet input and target).

The normalized frame difference (x[t+1] - x[t]) / (x[t+1] + x[t]) and the PPG
difference, each divided by its std over the whole video, with a zero row appended so
both keep T rows. A model
trained on the label predicts the pulse's derivative; `to_pulse` integrates it back
before evaluation.
"""

import numpy as np

from rppgkit.preprocessing.step import PreprocessingStep


class DiffNormalize(PreprocessingStep):
    """Normalized frame differences and PPG differences, each scaled to unit std.

    Attributes:
        frames: Name of the frames output, a network input.
        label: Name of the PPG output, a training target.
    """

    frames = "frames_diffnormalized"
    label = "ppg_diffnormalized"
    version = 1

    def __call__(self, frames: np.ndarray, ppg: np.ndarray) -> dict[str, np.ndarray]:
        """Computes the DiffNormalized frames and label of one video.

        Args:
            frames: Face video, uint8 (T, H, W, 3).
            ppg: Raw PPG, (T,).

        Returns:
            `{"frames_diffnormalized": float32 (T, H, W, 3),
            "ppg_diffnormalized": float32 (T,)}`; the last row is zero.
        """
        frames = frames.astype(np.float32)  # uint8 would wrap in x[t+1] +/- x[t]
        frame_diff = (frames[1:] - frames[:-1]) / (frames[1:] + frames[:-1] + 1e-7)
        return {
            self.frames: self.scale_and_pad(frame_diff),
            self.label: self.scale_and_pad(np.diff(ppg, axis=0)),
        }

    @staticmethod
    def to_pulse(prediction: np.ndarray) -> np.ndarray:
        """Integrates a prediction of `label` (the pulse's derivative) to a pulse."""
        return np.cumsum(prediction)

    @staticmethod
    def scale_and_pad(diff: np.ndarray) -> np.ndarray:
        """Divides by the std, appends one zero row; NaN (std 0) becomes zero."""
        with np.errstate(divide="ignore", invalid="ignore"):  # NaN handled below
            diff = diff / np.std(diff)
        diff = np.concatenate([diff, np.zeros_like(diff[:1])])
        diff[np.isnan(diff)] = 0
        return diff.astype(np.float32)
