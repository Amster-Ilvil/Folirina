"""Session-local incremental background repair; no OCR or reveal-mode state."""
from __future__ import annotations
import hashlib
import numpy as np
import cv2


def preview_is_current(expected, page, revision, closing):
    return not closing and expected == (str(page), revision)


class IncrementalRepair:
    """Cache one immutable base/mask/result, invalidated by document or model."""
    def __init__(self):
        self.key = None
        self.mask = None
        self.image = None

    def render(self, image, mask, identity, repair, margin=128):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('repair image must be uint8 HxWx3')
        if not np.all(np.isfinite(mask)):
            raise ValueError('repair mask must be finite')
        binary = np.asarray(mask) > 0
        if binary.shape != image.shape[:2]: raise ValueError('repair mask shape mismatch')
        key = (identity, margin, image.shape, image.dtype.str, hashlib.sha256(image.tobytes()).digest())
        reusable = key == self.key and self.mask is not None
        previous = self.mask if reusable else np.zeros(binary.shape, bool)
        added, removed = binary & ~previous, previous & ~binary
        result = self.image.copy() if reusable else image.copy()
        result[removed] = image[removed]
        diag = {'cache_reused': reusable, 'added_pixels': int(added.sum()),
                'removed_pixels': int(removed.sum()), 'model_calls': 0, 'inference_pixels': 0}
        if np.any(added):
            ys,xs = np.where(added)
            x,y = max(0,int(xs.min())-margin),max(0,int(ys.min())-margin)
            X,Y = min(image.shape[1],int(xs.max())+margin+1),min(image.shape[0],int(ys.max())+margin+1)
            m = added[y:Y,x:X].astype(np.uint8)*255
            repaired, details = repair(result[y:Y,x:X].copy(), m)
            if repaired.shape != result[y:Y,x:X].shape or repaired.dtype != image.dtype:
                raise ValueError('invalid incremental repair output')
            # A runner may return extra changed context. Only the new mask owns
            # writes; old repairs and outside-mask artwork stay exact.
            result[y:Y,x:X][m>0] = repaired[m>0]
            diag.update(model_calls=1, inference_pixels=int((X-x)*(Y-y)), repair=details)
        result[~binary] = image[~binary]
        self.key, self.mask, self.image = key, binary.copy(), result.copy()
        return result, diag
