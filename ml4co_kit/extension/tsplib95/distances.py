# -*- coding: utf-8 -*-
import functools
import math

from . import utils


__all__ = [
    'TYPES',
    'euclidean',
    'manhattan',
    'maximum',
    'geographical',
    'geographical_meters',
    'pseudo_euclidean',
    'xray',
]


def euclidean(start, end, round=utils.nint):
    """Return the Euclidean distance between start and end.

    This is capable of performing distance calculations for EUC_2D and
    EUC_3D problems. If ``round=math.ceil`` is passed, this is suitable for
    CEIL_2D problems as well.

    :param tuple start: *n*-dimensional coordinate
    :param tuple end: *n*-dimensional coordinate
    :param callable round: function to use to round the result
    :return: rounded distance
    """
    if len(start) != len(end):
        raise ValueError('dimension mismatch between start and end')

    square_distance = sum(d * d for d in utils.deltas(start, end))
    distance = math.sqrt(square_distance)

    return round(distance)


def manhattan(start, end, round=utils.nint):
    """Return the Manhattan distance between start and end.

    This is capable of performing distance calculations for MAN_2D and
    MAN_3D problems.

    :param tuple start: *n*-dimensional coordinate
    :param tuple end: *n*-dimensional coordinate
    :param callable round: function to use to round the result
    :return: rounded distance
    """
    if len(start) != len(end):
        raise ValueError('dimension mismatch between start and end')

    distance = sum(abs(d) for d in utils.deltas(start, end))

    return round(distance)


def maximum(start, end, round=utils.nint):
    """Return the Maximum distance between start and end.

    This is capable of performing distance calculations for MAX_2D and
    MAX_3D problems.

    :param tuple start: *n*-dimensional coordinate
    :param tuple end: *n*-dimensional coordinate
    :param callable round: function to use to round the result
    :return: rounded distance
    """
    if len(start) != len(end):
        raise ValueError('dimension mismatch between start and end')

    distance = max(abs(d) for d in utils.deltas(start, end))

    return round(distance)


def geographical(start, end, round=utils.nint, radius=6378.388):
    """Return the geographical distance between start and end.

    This is capable of performing distance calculations for GEO problems.

    :param tuple start: *n*-dimensional coordinate
    :param tuple end: *n*-dimensional coordinate
    :param callable round: function to use to round the result
    :param float radius: the radius of the Earth
    :return: rounded distance
    """
    if len(start) != len(end):
        raise ValueError('dimension mismatch between start and end')

    start = utils.RadianGeo(start)
    end = utils.RadianGeo(end)

    q1 = math.cos(start.lng - end.lng)
    q2 = math.cos(start.lat - end.lat)
    q3 = math.cos(start.lat + end.lat)
    cosine = 0.5 * ((1 + q1) * q2 - (1 - q1) * q3)
    return int(radius * math.acos(max(-1.0, min(1.0, cosine))) + 1.0)


def geographical_meters(start, end, radius=6378.388):
    """Return Concorde GEOM integer meters for (latitude, longitude) in decimal degrees.

    The Earth radius is specified in kilometers, as for GEO.
    """
    lat1, lng1 = (math.pi * float(x) / 180.0 for x in start)
    lat2, lng2 = (math.pi * float(x) / 180.0 for x in end)

    # Concorde's atan2 formulation remains accurate for short distances.
    delta = lng1 - lng2
    s = math.sin(delta / 2.0)
    c = math.cos(delta / 2.0)
    x = math.cos(lat2) * math.sin(delta)
    y = math.sin(lat1 + lat2) * s * s - math.sin(lat1 - lat2) * c * c
    z = math.cos(lat1 - lat2) * c * c - math.cos(lat1 + lat2) * s * s
    angle = math.atan2(math.sqrt(x * x + y * y), z)
    return int(radius * 1000.0 * angle + 1.0)


def pseudo_euclidean(start, end, round=utils.nint):
    """Return the pseudo-Euclidean distance between start and end.

    This is capable of performing distance calculations for ATT problems.

    :param tuple start: *n*-dimensional coordinate
    :param tuple end: *n*-dimensional coordinate
    :param callable round: function to use to round the result
    :return: rounded distance
    """
    if len(start) != len(end):
        raise ValueError('dimension mismatch between start and end')

    square_sum = sum(d * d for d in utils.deltas(start, end))
    value = math.sqrt(square_sum / 10)

    # with nint does this not equate to ceil? and what about other cases?
    distance = round(value)
    if distance < value:
        distance += 1
    return distance


def xray(start, end, sx=1.0, sy=1.0, sz=1.0, round=utils.nint):
    """Return x-ray crystallography distance.

    This is capable of performing distance calculations for xray
    crystallography problems. As is, it is suitable for XRAY1 problems.
    However, using ``sx=1.25``, ``sy=1.5``, and ``sz=1.15`` makes it suitable
    for XRAY2 problems.

    :param tuple start: 3-dimensional coordinate
    :param tuple end: 3-dimensional coordinate
    :param float sx: x motor speed
    :param float sy: y motor speed
    :param float sz: z motor speed
    :return: distance
    """
    if len(start) != len(end) or len(start) != 3:
        raise ValueError('start and end must be 3-dimensional')

    dx = abs(start[0] - end[0])
    dx = min(dx, abs(dx - 360))
    dy = abs(start[1] - end[1])
    dz = abs(start[2] - end[2])

    distance = max(dx / sx, dy / sy, dz / sz)
    return round(100.0 * distance)


#: Map of distance function types to distance functions
TYPES = {
    'EUC_2D': euclidean,
    'EUC_3D': euclidean,
    'MAX_2D': maximum,
    'MAX_3D': maximum,
    'MAN_2D': manhattan,
    'MAN_3D': manhattan,
    'CEIL_2D': functools.partial(euclidean, round=math.ceil),
    'GEO': geographical,
    'GEOM': geographical_meters,
    'ATT': pseudo_euclidean,
    'XRAY1': xray,
    'XRAY2': functools.partial(xray, sx=1.25, sy=1.5, sz=1.15),
}
