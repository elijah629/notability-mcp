"""Write normalized polyline samples as vector previews and optional raw JSON."""
import html
import json
import math


def save_sample(points, svg, raw, threshold, seed, latex):
    strokes = []
    for x, y, pen in points:
        if not all(math.isfinite(value) for value in (x, y, pen)):
            raise ValueError("The model produced non-finite ink.")
        if not strokes or pen >= threshold:
            strokes.append([])
        strokes[-1].append([x, y])
    xs, ys = (list(axis) for axis in zip(*(point for stroke in strokes for point in stroke)))
    padding, pen_width = .055, .012
    view = (min(xs) - padding, min(ys) - padding,
            max(xs) - min(xs) + padding * 2, max(ys) - min(ys) + padding * 2)
    box = " ".join(f"{value:.6f}" for value in view)
    elements = []
    for stroke in strokes:
        if len(stroke) == 1:
            x, y = stroke[0]
            elements.append(f'<circle cx="{x:.6f}" cy="{y:.6f}" r="{pen_width / 2}"/>')
        else:
            coordinates = " ".join(f"{x:.6f},{y:.6f}" for x, y in stroke)
            elements.append(f'<polyline points="{coordinates}" fill="none" stroke="currentColor"/>')
    svg.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        raw.parent.mkdir(parents=True, exist_ok=True)
    with svg.open("x", encoding="utf-8") as file:
        file.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">\n'
                   f'  <title>{html.escape(latex)}</title>\n'
                   f'  <g stroke-width="{pen_width}" stroke-linecap="round" '
                   'stroke-linejoin="round" fill="currentColor">\n'
                   + "".join(f"    {element}\n" for element in elements)
                   + "  </g>\n</svg>\n")
    if raw is not None:
        with raw.open("x", encoding="utf-8") as file:
            json.dump(dict(latex=latex, seed=seed, strokes=strokes), file, ensure_ascii=False)
            file.write("\n")
    return len(strokes)
