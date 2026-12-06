from agents.perception import _iou, _nms, _seg


def test_iou_identical_boxes():
    box = [10, 10, 100, 50]

    result = _iou(box, box)

    assert abs(result - 1.0) < 1e-6


def test_iou_non_overlapping_boxes():
    box1 = [0, 0, 50, 50]
    box2 = [100, 100, 50, 50]

    result = _iou(box1, box2)

    assert result == 0.0


def test_nms_removes_duplicate_boxes():
    boxes = [
        {"type": "input", "bbox": [10, 10, 100, 40]},
        {"type": "input", "bbox": [12, 12, 100, 40]}
    ]

    result = _nms(boxes)

    assert len(result) == 1


def test_nms_keeps_separate_boxes():
    boxes = [
        {"type": "input", "bbox": [10, 10, 100, 40]},
        {"type": "input", "bbox": [200, 200, 100, 40]}
    ]

    result = _nms(boxes)

    assert len(result) == 2


def test_seg_combines_words():
    words = [
        (10, 20, 30, 15, "Hello", 90),
        (45, 20, 25, 15, "World", 80)
    ]

    result = _seg(words)

    assert result["text"] == "Hello World"
    assert result["bbox"] == [10, 20, 60, 15]
    assert result["conf"] == 85.0