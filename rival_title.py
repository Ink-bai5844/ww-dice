"""Verify an opponent title across the challenge and equipment pages."""

import cv2
import numpy as np


def same_title(reference, area) -> bool:
    """Locate the complete title, then verify each character-width segment."""
    if (
        reference.shape != (48, 408)
        or area.ndim != 2
        or area.shape[0] < 48
        or area.shape[1] < 408
        or reference.dtype != np.uint8
        or area.dtype != np.uint8
    ):
        return False

    # The same light lettering appears over two different animated backgrounds.
    ref = cv2.subtract(reference, 128)
    search = cv2.subtract(area, 128)
    method = cv2.TM_CCOEFF_NORMED
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(search, ref, method))
    if score < 0.84:
        return False
    row = search[y : y + 48]
    # Reject a match that starts partway through a longer title.
    if np.count_nonzero(row[:, max(0, x - 24) : x] > 37) > 30:
        return False

    # Chinese glyphs advance about 47 px in the normalized UI. One changed
    # suffix can leave the whole line highly correlated on long names.
    found = False
    match = row[:, x : x + 408]
    for left in range(0, 408, 47):
        a, b = ref[:, left : left + 47], match[:, left : left + 47]
        if max(np.count_nonzero(a > 37), np.count_nonzero(b > 37)) < 30:
            continue
        if min(a.std(), b.std()) < 8 or cv2.matchTemplate(a, b, method)[0, 0] < 0.80:
            return False
        found = True
    return found
