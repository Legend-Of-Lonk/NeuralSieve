def is_spatial_image(spec): return spec.modality == "image" and spec.structure == "spatial"

def resize(image, width, height):
    if hasattr(image, "resize") and image.__class__.__module__.startswith("PIL"):
        return image.resize((width, height))
    h, w = len(image), len(image[0]); out = []
    for y in range(height):
        sy = min(h - 1, int(y * h / height)); row = []
        for x in range(width): row.append(list(image[sy][min(w - 1, int(x * w / width))]))
        out.append(row)
    return out
