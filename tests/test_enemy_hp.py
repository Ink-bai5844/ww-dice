from pathlib import Path
import unittest

import cv2
import numpy as np

from hud import enemy_hp


class EnemyHP(unittest.TestCase):
    def test_small_upper_loop_on_eight(self):
        path = Path(__file__).parent / "frames" / "health_875.png"
        crop = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        frame = np.zeros((424, 1976, 3), np.uint8)
        for scale in (1, 0.75, 0.5):
            with self.subTest(scale=scale):
                small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                frame[368:424, 1824:1976] = cv2.resize(small, (152, 56))
                self.assertEqual(enemy_hp(frame), 875)

        # A missing leading digit must not be read as 75.
        frame[:, :1860] = 0
        self.assertIsNone(enemy_hp(frame))
