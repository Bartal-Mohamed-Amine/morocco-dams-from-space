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


class Looks:
    """All the looks at one lake. Ten years of masks fit in memory because a pixel is one bit."""

    def __init__(self, shape):
        self.shape, self.days, self.packed = shape, [], []

    def add(self, day, wet, hidden):
        self.days.append(day)
        self.packed.append((np.packbits(wet), np.packbits(hidden)))

    def __iter__(self):
        size = self.shape[0] * self.shape[1]
        for day, masks in zip(self.days, self.packed):
            yield day, *(np.unpackbits(m, count=size).reshape(self.shape).astype(bool) for m in masks)


def basin(looks, most_hidden=0.05, least_share=0.005, often=0.2):
    """Everywhere the lake has been, in several clear images so that one error is not enough."""
    count, clear = np.zeros(looks.shape, int), 0
    for _, wet, hidden in looks:
        if hidden.mean() < most_hidden:
            count += wet
            clear += 1
    ever, _ = ndimage.label(count >= max(2, least_share * clear), structure=np.ones((3, 3)))
    # The lake is where water is usual. A mountain shadow can be larger, but it comes and goes.
    heart = largest(count >= often * clear)
    return np.isin(ever, np.unique(ever[heart & (ever > 0)]))


def order(looks, where, days=None):
    """How often each pixel is wet when it can be seen: 1 at the bottom, near 0 at the top.

    A lake fills like a bathtub, so this ranks the pixels from the lowest to the highest.
    """
    visible, wets = np.zeros(looks.shape, int), np.zeros(looks.shape, int)
    for day, wet, hidden in looks:
        if days is None or day in days:
            visible += ~hidden & where
            wets += wet & ~hidden & where
    return np.divide(wets, visible, out=np.zeros(looks.shape), where=visible > 0)


def steady(days, areas, around=9, most_days=90, drop=0.6, jump=1.6, both_sides=False):
    """Which areas are believable, given the ones before and after.

    Muddy water or glare can make a full lake look empty for a few images. A lake that
    really empties stays empty, so an area is refused only if it is far below (or above)
    what was seen both before and after. The newest images have no after, so a sudden drop
    waits for confirmation, but a sudden rise is accepted: floods are fast.
    """
    days, areas = np.asarray(days, 'datetime64[D]'), np.asarray(areas, float)
    gaps = (days[None, :] - days[:, None]) / np.timedelta64(1, 'D')
    keep = np.ones(len(days), bool)
    for i in range(len(days)):
        sides = [areas[(gaps[i] < 0) & (gaps[i] >= -most_days)][-around:], areas[(gaps[i] > 0) & (gaps[i] <= most_days)][:around]]
        usual = [np.median(side) for side in sides if len(side) >= 3]
        if len(usual) > both_sides:
            keep[i] = areas[i] >= drop * min(usual) and (len(usual) < 2 or areas[i] <= jump * max(usual))
    return keep


def survey(looks):
    """The lake's rings, and its area on every day that a water level can explain."""
    where = basin(looks)
    rank = order(looks, where)
    # Images that no water level can explain, or that contradict their neighbours, are dropped, then the ranking is made again
    areas = believable({day: fill(rank, wet, hidden, where) for day, wet, hidden in looks})
    rank = order(looks, where, areas)
    areas = {day: fill(rank, wet, hidden, where) for day, wet, hidden in looks}
    return where, rank, {day: area for day, area in areas.items() if area is not None}


def believable(areas):
    """First drop the runs of absurd areas, then the smaller spikes that they were hiding."""
    areas = {day: area for day, area in areas.items() if area is not None}  # in order of time
    for rule in ({}, {'around': 5, 'drop': .85, 'jump': 1.15, 'both_sides': True}):
        areas = {day: areas[day] for day, ok in zip(areas, steady(list(areas), list(areas.values()), **rule)) if ok}
    return areas


def fill(rank, mask, hidden, where, least_visible=0.3, least_agreement=0.9):
    """Lake area in km2, even when clouds or glare hide a part of it.

    Tries every water level and keeps the one that agrees best with the pixels in view.
    Returns None when too little is visible, or when no level explains the image.
    """
    view = where & ~hidden
    if view.sum() < least_visible * where.sum():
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


def match(days, areas, official, most_days=3, most_gap=12):
    """Give each official volume the area of its day: between two images, or from one very close."""
    pairs = []
    for day, volume in official:
        gaps = (days - day) / np.timedelta64(1, 'D')
        before, after = gaps[gaps <= 0], gaps[gaps >= 0]
        if len(before) and len(after) and after[0] - before[-1] <= most_gap:
            pairs.append((day, float(np.interp(0, gaps, areas)), volume))
        elif len(gaps) and np.abs(gaps).min() <= most_days:
            pairs.append((day, float(areas[int(np.abs(gaps).argmin())]), volume))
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
