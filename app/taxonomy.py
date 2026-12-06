"""One class order shared by dataset conversion, training and serving."""

CLASSES = [
    {"id": 0, "code": "D00", "name": "Nứt dọc", "slug": "longitudinal_crack", "color": "#38bdf8"},
    {"id": 1, "code": "D10", "name": "Nứt ngang", "slug": "transverse_crack", "color": "#a78bfa"},
    {"id": 2, "code": "D20", "name": "Nứt mạng lưới", "slug": "alligator_crack", "color": "#fbbf24"},
    {"id": 3, "code": "D40", "name": "Ổ gà", "slug": "pothole", "color": "#fb7185"},
]
CODE_TO_ID = {item["code"]: item["id"] for item in CLASSES}


def validate_names(names):
    """Reject COCO models and swapped class orders instead of mislabelling boxes."""
    values = [names.get(i) for i in range(4)] if isinstance(names, dict) else list(names)
    if len(names) != 4 or any(
        value not in (item["code"], item["slug"]) for value, item in zip(values, CLASSES)
    ):
        raise ValueError("Mô hình phải có đúng thứ tự nhãn D00, D10, D20, D40.")
