from checks.contrast import contrast_ratio


def test_black_and_white_contrast():
    ratio = contrast_ratio((0, 0, 0), (255, 255, 255))

    assert round(ratio, 2) == 21.00


def test_same_color_contrast():
    ratio = contrast_ratio((100, 100, 100), (100, 100, 100))

    assert round(ratio, 2) == 1.00