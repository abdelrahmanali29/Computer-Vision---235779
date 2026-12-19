"""Bubble-sheet template: layout shared by the sheet generator and the grader."""
import cv2
import numpy as np

W, H = 1240, 1754            # A4 at 150 dpi
MARK = 60                    # corner-marker side (px)
MARGIN = 60                  # marker distance from the page edge
N_Q, OPTIONS = 20, "ABCDE"   # 20 questions, 5 options
R = 18                       # bubble radius
COL_X = (230, 760)           # x of option A in column 1 and column 2
DX, DY = 70, 80              # spacing between options / between questions
TOP_Y = 420                  # y of question 1


def marker_centers():
    """Centres of the 4 black squares in template pixels: TL, TR, BR, BL."""
    c = MARGIN + MARK / 2
    return np.float32([[c, c], [W - c, c], [W - c, H - c], [c, H - c]])


def bubble_centers():
    """{(question, option): (x, y)} for all 20 x 5 bubbles (0-based indices)."""
    centers = {}
    for q in range(N_Q):
        col, row = divmod(q, N_Q // 2)
        y = TOP_Y + row * DY
        for o in range(len(OPTIONS)):
            centers[(q, o)] = (COL_X[col] + o * DX, y)
    return centers


def make_template():
    """Blank printable sheet (BGR image)."""
    page = np.full((H, W, 3), 255, np.uint8)
    half = MARK // 2
    for x, y in marker_centers():
        cv2.rectangle(page, (int(x - half), int(y - half)), (int(x + half), int(y + half)), (0, 0, 0), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "CSE381 Quiz - Answer Sheet", (230, 200), font, 1.4, (0, 0, 0), 3)
    cv2.putText(page, "Fill ONE bubble per question completely.", (230, 260), font, 0.8, (0, 0, 0), 2)
    cv2.putText(page, "Name: ____________________________", (230, 330), font, 0.8, (0, 0, 0), 2)
    centers = bubble_centers()
    for q in range(N_Q):
        x0, y0 = centers[(q, 0)]
        cv2.putText(page, f"{q + 1:>2}", (x0 - 85, y0 + 10), font, 0.8, (0, 0, 0), 2)
        for o, letter in enumerate(OPTIONS):
            x, y = centers[(q, o)]
            cv2.circle(page, (x, y), R, (0, 0, 0), 2)
            cv2.putText(page, letter, (x - 7, y + 7), font, 0.55, (0, 0, 0), 1)
    return page
