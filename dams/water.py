"""From light to water: which pixels are the lake, how large it is, how much it holds."""
import numpy as np
from scipy import ndimage

from .scenes import PIXEL


def water(green, infrared, threshold=0.0):
    """Water reflects green light and absorbs shortwave infrared. Land does the opposite."""
    return (green - infrared) / (green + infrared) > threshold


def largest(mask):
    """Keep the lake, drop ponds, rivers and shadows."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if not count:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def basin(masks):
    """Everywhere the lake has been, in at least two images so that one error is not enough."""
    return largest(np.sum(masks, axis=0) >= 2)


def order(masks, hidden, where):
    """How often each pixel is wet when it can be seen: 1 at the bottom, near 0 at the top.

    A lake fills like a bathtub, so this ranks the pixels from the lowest to the highest.
    """
    visible = np.sum(~hidden & where, axis=0)
    wet = np.sum(masks & ~hidden & where, axis=0)
    return np.divide(wet, visible, out=np.zeros(where.shape), where=visible > 0)


def fill(rank, mask, hidden, where, least_visible=0.3, least_agreement=0.9, least_bottom=0.8):
    """Lake area in km2, even when clouds or glare hide a part of it.

    Tries every water level and keeps the one that agrees best with the pixels in view.
    Returns None when too little is visible, when no level explains the image, or when
    the bottom of the lake, wet in 9 images out of 10, looks dry: the water was misread.
    """
    view = where & ~hidden
    if view.sum() < least_visible * where.sum():
        return None
    bottom = view & (rank >= .9)
    if bottom.any() and mask[bottom].mean() < least_bottom:
        return None
    ranks, wet = rank[view], mask[view]
    from_low = np.argsort(-ranks, kind='stable')
    ranks, wet = ranks[from_low], wet[from_low]
    # Right if wet below the level, or dry above it, for a level after each pixel
    right = np.concatenate([[0], np.cumsum(wet)]) + (~wet).sum() - np.concatenate([[0], np.cumsum(~wet)])
    # A level cannot pass between two pixels of the same rank
    allowed = np.concatenate([[True], ranks[1:] != ranks[:-1], [True]])
    best = int(np.argmax(np.where(allowed, right, -1)))
    if right[best] < least_agreement * len(wet):
        return None
    if best == 0:
        return 0.0
    return float((where & (rank >= ranks[best - 1])).sum() * PIXEL ** 2 / 1e6)


class Curve:
    """Volume from area: volume = a * area ** b, the usual shape of a valley."""

    def fit(self, areas, volumes):
        self.b, self.log_a = np.polyfit(np.log(areas), np.log(volumes), 1)
        return self

    def predict(self, areas):
        return np.exp(self.log_a) * np.asarray(areas, float) ** self.b


def match(days, areas, official, most_days=3):
    """Pair each official volume with the nearest image, at most `most_days` away."""
    pairs = []
    for day, volume in official:
        gaps = np.abs((days - day) / np.timedelta64(1, 'D'))
        if len(gaps) and gaps.min() <= most_days:
            pairs.append((day, areas[int(gaps.argmin())], volume))
    return pairs


def honest_errors(pairs, apart=10):
    """Error on each official volume when it, and every date near it, is kept out of the fit."""
    days = np.array([p[0] for p in pairs])
    areas, volumes = np.array([p[1] for p in pairs]), np.array([p[2] for p in pairs])
    guesses = []
    for i, day in enumerate(days):
        far = np.abs((days - day) / np.timedelta64(1, 'D')) > apart
        guesses.append(Curve().fit(areas[far], volumes[far]).predict(areas[i]))
    return np.array(guesses), volumes
