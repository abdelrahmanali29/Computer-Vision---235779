"""Futsal court template in metres (40 x 20 m) + the top-down tactical diagram.
X runs along the length (0..40), Y across (0..20); origin = near-left corner."""
import cv2
import numpy as np

LENGTH, WIDTH = 40.0, 20.0
CIRCLE_R = 3.0
POSTS_Y = (8.5, 11.5)        # goal 3 m wide, centred on the goal line
AREA_R = 6.0                 # penalty area: quarter circles of 6 m around each post
LINE_W = 0.08                # painted line width (m)

# near-left, near-right, far-right, far-left
CORNERS = np.float32([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]])


def transform(pts, H):
    """Apply a 3x3 homography to an (N, 2) array of points."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(H, np.float64)).reshape(-1, 2)


def markings():
    """Every court line as a polyline in metres."""
    out = [np.float64([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH], [0, 0]]),
           np.float64([[LENGTH / 2, 0], [LENGTH / 2, WIDTH]])]
    t = np.linspace(0, 2 * np.pi, 120)
    out.append(np.stack([LENGTH / 2 + CIRCLE_R * np.cos(t), WIDTH / 2 + CIRCLE_R * np.sin(t)], 1))
    for gx, sgn in ((0.0, 1.0), (LENGTH, -1.0)):
        a = np.linspace(-np.pi / 2, 0, 40)
        lower = np.stack([gx + sgn * AREA_R * np.cos(a), POSTS_Y[0] + AREA_R * np.sin(a)], 1)
        b = np.linspace(0, np.pi / 2, 40)
        upper = np.stack([gx + sgn * AREA_R * np.cos(b), POSTS_Y[1] + AREA_R * np.sin(b)], 1)
        out.append(np.concatenate([lower, upper]))
    return out


def sample_points(step=0.1):
    """Points every ~step metres along all markings (used for the template-fit score)."""
    pts = []
    for pl in markings():
        for p, q in zip(pl[:-1], pl[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(q - p) / step)))
            pts.append(np.linspace(p, q, n, endpoint=False))
    return np.concatenate(pts)


def draw(img, H_m2px, color=(255, 255, 255), thickness=2):
    """Draw the template on an image through a metres -> pixels homography."""
    for pl in markings():
        pts = np.round(transform(pl, H_m2px)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
    return img


PPM, MARGIN = 20, 2.0        # tactical diagram: 20 px per metre, 2 m border


def diagram_matrix(ppm=PPM, margin=MARGIN):
    """Metres -> diagram pixels (Y flipped, so the near touchline is at the bottom)."""
    return np.float64([[ppm, 0, margin * ppm], [0, -ppm, (WIDTH + margin) * ppm], [0, 0, 1]])


def diagram_size(ppm=PPM, margin=MARGIN):
    return int((LENGTH + 2 * margin) * ppm), int((WIDTH + 2 * margin) * ppm)


def blank_diagram():
    w, h = diagram_size()
    img = np.full((h, w, 3), (60, 130, 60), np.uint8)
    return draw(img, diagram_matrix(), (255, 255, 255), 2)
