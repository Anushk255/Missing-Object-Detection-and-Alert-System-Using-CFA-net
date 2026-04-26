# alert.py

def save_missing_crop(reference_image, ref_boxes, missing):

    crops = {}

    for name, x1, y1, x2, y2 in ref_boxes:
        if name in missing:
            crop = reference_image[y1:y2, x1:x2]
            crops[name] = crop

    return crops
