from collections import deque
from PIL import Image, ImageDraw

# Параметри полотна (canvas size)
WIDTH = 960
HEIGHT = 540

# Вхідний та вихідні файли
INPUT_FILE = "DS5.txt"
OUTPUT_CENTROIDS = "centroids_DS5.png"
OUTPUT_VORONOI = "result_lab4_DS5.png"

# Кольори у форматі RGBA
BACKGROUND_COLOR = (255, 255, 255, 255)  # білий фон
DATASET_COLOR = (0, 0, 0, 26)            # чорний колір із насиченістю ~10% (255 * 0.1 ≈ 26)
CENTROID_COLOR = (220, 0, 0, 255)        # червоний колір центрів ваги
VORONOI_COLOR = (0, 0, 255, 255)         # синій колір ребер діаграми Вороного

# Радіус 2 пкс навколо центрального пікселя дає круг діаметром 5 пкс (від c-2 до c+2 включно)
CENTROID_RADIUS = 2


def read_points(file_path: str) -> list[tuple[int, int]]:
    """Зчитує пари цілих координат (x, y) із текстового файлу."""
    points: list[tuple[int, int]] = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) >= 2:
                points.append((int(parts[0]), int(parts[1])))
    return points


def find_connected_components(points: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """
    Ділить множину точок на зв'язані області за допомогою пошуку в ширину (BFS)
    із використанням 8-зв'язності (горизонтальні, вертикальні та діагональні сусіди).
    """
    unvisited = set(points)
    components: list[list[tuple[int, int]]] = []
    neighbors = [
        (-1, -1), (0, -1), (1, -1),
        (-1, 0),           (1, 0),
        (-1, 1),  (0, 1),  (1, 1),
    ]

    while unvisited:
        start = unvisited.pop()
        queue = deque([start])
        component = [start]

        while queue:
            x, y = queue.popleft()
            for dx, dy in neighbors:
                nxt = (x + dx, y + dy)
                if nxt in unvisited:
                    unvisited.remove(nxt)
                    queue.append(nxt)
                    component.append(nxt)

        components.append(component)

    return components


def compute_centroids(components: list[list[tuple[int, int]]]) -> list[tuple[float, float]]:
    """Знаходить центри ваги (середнє арифметичне координат) для кожної зв'язаної області."""
    centroids: list[tuple[float, float]] = []
    for comp in components:
        n = len(comp)
        cx = sum(p[0] for p in comp) / n
        cy = sum(p[1] for p in comp) / n
        centroids.append((cx, cy))
    return centroids


def clip_polygon_halfplane(
    polygon: list[tuple[float, float]],
    a: float,
    b: float,
    c: float,
) -> list[tuple[float, float]]:
    """
    Відсікає опуклий многокутник півплощиною a*x + b*y <= c
    (алгоритм Сазерленда-Ходгмана для однієї межі).
    """
    if not polygon:
        return []

    clipped: list[tuple[float, float]] = []
    prev = polygon[-1]
    prev_val = a * prev[0] + b * prev[1] - c
    prev_in = prev_val <= 0.0

    for curr in polygon:
        curr_val = a * curr[0] + b * curr[1] - c
        curr_in = curr_val <= 0.0

        if curr_in:
            if not prev_in:
                t = prev_val / (prev_val - curr_val)
                ix = prev[0] + t * (curr[0] - prev[0])
                iy = prev[1] + t * (curr[1] - prev[1])
                clipped.append((ix, iy))
            clipped.append(curr)
        elif prev_in:
            t = prev_val / (prev_val - curr_val)
            ix = prev[0] + t * (curr[0] - prev[0])
            iy = prev[1] + t * (curr[1] - prev[1])
            clipped.append((ix, iy))

        prev = curr
        prev_val = curr_val
        prev_in = curr_in

    return clipped


def compute_voronoi_cells(
    sites: list[tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """
    Будує комірки діаграми Вороного в межах полотна [0; WIDTH-1] x [0; HEIGHT-1]
    шляхом послідовного перетину півплощин, заданих серединними перпендикулярами.
    """
    bounding_box = [
        (0.0, 0.0),
        (float(WIDTH - 1), 0.0),
        (float(WIDTH - 1), float(HEIGHT - 1)),
        (0.0, float(HEIGHT - 1)),
    ]

    cells: list[list[tuple[float, float]]] = []
    for i, (xi, yi) in enumerate(sites):
        cell = list(bounding_box)
        for j, (xj, yj) in enumerate(sites):
            if i == j:
                continue
            a = xj - xi
            b = yj - yi
            if a == 0.0 and b == 0.0:
                continue
            mx = (xi + xj) / 2.0
            my = (yi + yj) / 2.0
            c = a * mx + b * my
            cell = clip_polygon_halfplane(cell, a, b, c)
            if not cell:
                break
        cells.append(cell)

    return cells


def to_screen(x: float, y: float) -> tuple[float, float]:
    """Перетворює декартові координати (0; 0 внизу ліворуч) в екранні (0; 0 вгорі ліворуч)."""
    return (x, HEIGHT - 1 - y)


def is_canvas_border(p1: tuple[float, float], p2: tuple[float, float], eps: float = 1e-6) -> bool:
    """Перевіряє, чи лежить відрізок повністю на зовнішній рамці полотна."""
    max_x = WIDTH - 1
    max_y = HEIGHT - 1
    return (
        (p1[0] <= eps and p2[0] <= eps)
        or (p1[0] >= max_x - eps and p2[0] >= max_x - eps)
        or (p1[1] <= eps and p2[1] <= eps)
        or (p1[1] >= max_y - eps and p2[1] >= max_y - eps)
    )


def create_base_with_dataset(points: list[tuple[int, int]]) -> Image.Image:
    """Створює біле полотно 960x540 і накладає точки вихідного датасету (чорний 10%)."""
    base = Image.new("RGBA", (WIDTH, HEIGHT), BACKGROUND_COLOR)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    pixels = overlay.load()

    for x, y in points:
        sx = x
        sy = HEIGHT - 1 - y
        if 0 <= sx < WIDTH and 0 <= sy < HEIGHT:
            pixels[sx, sy] = DATASET_COLOR

    return Image.alpha_composite(base, overlay)


def draw_centroids(draw: ImageDraw.ImageDraw, centroids: list[tuple[float, float]]) -> None:
    """Малює центри ваги кругами діаметром 5 пкс."""
    for cx, cy in centroids:
        sx, sy = to_screen(cx, cy)
        rx, ry = round(sx), round(sy)
        bbox = [
            rx - CENTROID_RADIUS,
            ry - CENTROID_RADIUS,
            rx + CENTROID_RADIUS,
            ry + CENTROID_RADIUS,
        ]
        draw.ellipse(bbox, fill=CENTROID_COLOR)


def draw_voronoi_edges(
    draw: ImageDraw.ImageDraw,
    cells: list[list[tuple[float, float]]],
) -> None:
    """Малює внутрішні ребра діаграми Вороного."""
    for cell in cells:
        n = len(cell)
        if n < 2:
            continue
        for i in range(n):
            p1 = cell[i]
            p2 = cell[(i + 1) % n]
            if is_canvas_border(p1, p2):
                continue
            sp1 = to_screen(p1[0], p1[1])
            sp2 = to_screen(p2[0], p2[1])
            draw.line([sp1, sp2], fill=VORONOI_COLOR, width=1)


def main() -> None:
    # 1. Зчитування датасету
    points = read_points(INPUT_FILE)
    if not points:
        print("Файл датасету порожній або не містить коректних координат.")
        return

    # 2. Поділ на зв'язані області
    components = find_connected_components(points)

    # 3. Обчислення центрів ваги кожної області
    centroids = compute_centroids(components)

    # 4. Побудова діаграми Вороного за множиною центрів ваги
    voronoi_cells = compute_voronoi_cells(centroids)

    # 5. Зображення 1: вихідний датасет (10% чорного) + центри ваги (круги 5 пкс)
    img_centroids = create_base_with_dataset(points)
    draw_c = ImageDraw.Draw(img_centroids)
    draw_centroids(draw_c, centroids)
    img_centroids.convert("RGB").save(OUTPUT_CENTROIDS, format="PNG")

    # 6. Зображення 2: вихідний датасет (10% чорного) + діаграма Вороного + центри ваги
    img_voronoi = create_base_with_dataset(points)
    draw_v = ImageDraw.Draw(img_voronoi)
    draw_voronoi_edges(draw_v, voronoi_cells)
    draw_centroids(draw_v, centroids)
    img_voronoi.convert("RGB").save(OUTPUT_VORONOI, format="PNG")

    print(f"Зчитано точок: {len(points)}")
    print(f"Знайдено зв'язаних областей (центрів ваги): {len(centroids)}")
    for idx, (cx, cy) in enumerate(centroids, start=1):
        print(f"  Область {idx}: точок = {len(components[idx - 1])}, центр ваги = ({cx:.2f}; {cy:.2f})")
    print(f"Зображення збережено у: {OUTPUT_CENTROIDS}, {OUTPUT_VORONOI}")


if __name__ == "__main__":
    main()