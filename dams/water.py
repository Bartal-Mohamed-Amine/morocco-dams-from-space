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


def area(mask, hidden, where, most_hidden=0.02):
    """Lake area in km2, or None when clouds hide too much of the basin."""
    if hidden[where].mean() > most_hidden:
        return None
    return float((mask & where).sum() * PIXEL ** 2 / 1e6)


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
