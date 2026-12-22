"""Shared by training and the live app, so both see identical input."""
import cv2
import numpy as np

FPS = 5              # analysis rate, frames per second
FRAMES = 16          # window length in analysis frames (3.2 s)
STRIDE = 8           # windows overlap by half
STORE = 182          # stored crop size; training random-crops to SIZE
SIZE = 160           # model input size
PAD = 0.25           # context added around the person, hands and shelf included
PICK = {"x3d_s": np.linspace(0, FRAMES - 1, 13).round().astype(int), "x3d_xs": np.linspace(0, FRAMES - 1, 4).round().astype(int)}
NORM = ((np.arange(256, dtype=np.float32) / 255 - 0.45) / 0.225)    # Kinetics normalisation of every pixel value


def window_box(boxes, w, h):
    """One fixed square (x0, y0, side) around a person for a whole window, so the crop does not jitter."""
    b = np.asarray(boxes, float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max(x1 - x0, y1 - y0) * (1 + PAD)
    return (x0 + x1 - side) / 2, (y0 + y1 - side) / 2, max(side, 2.0)


def crop(frame, box, size=STORE):
    """Square crop resized to size; areas outside the frame are black."""
    x0, y0, side = box
    s = size / side
    return cv2.warpAffine(frame, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (size, size),
                          flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def to_input(clip, name):
    """uint8 RGB (FRAMES, S, S, 3) -> float32 (3, T, SIZE, SIZE), centre-cropped and Kinetics-normalised."""
    o = (clip.shape[1] - SIZE) // 2
    return NORM[clip[PICK[name], o:o + SIZE, o:o + SIZE]].transpose(3, 0, 1, 2)


def build_model(name, pretrained=True):
    import torch
    from pytorchvideo.models import hub
    m = getattr(hub, name)(pretrained=pretrained)
    m.blocks[-1].proj = torch.nn.Linear(2048, 1)
    return m
