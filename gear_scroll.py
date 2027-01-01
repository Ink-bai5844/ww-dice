"""Measure vertical travel inside the four-column inventory, in reference pixels."""

import cv2
import numpy as np


def travel(before, after, down=True):
    """Require substantial, unambiguous overlap even when a row has duplicates."""
    if not down:
        before, after = after, before
    votes = []
    # Hover magnifies a card in one column. Measure each strip independently.
    for x in (202, 377, 552, 727):
        blocks = [
            cv2.resize(
                im[290:1195, x - 60 : x + 60], (36, 905), interpolation=cv2.INTER_AREA
            )
            for im in (before, after)
        ]
        anchor = blocks[0][420:900]
        if anchor.std() < 10:
            continue
        scores = cv2.matchTemplate(blocks[1], anchor, cv2.TM_CCOEFF_NORMED).ravel()
        y = int(np.argmax(scores))
        competitor = scores[np.abs(np.arange(len(scores)) - y) > 12].max()
        if scores[y] >= 0.84 and competitor < scores[y] - 0.035:
            votes.append(420 - y)
    if len(votes) < 2 or max(votes) - min(votes) > 2:
        return None
    delta = round(float(np.median(votes)))
    if delta < -2:
        return None
    return delta if delta > 2 else 0
