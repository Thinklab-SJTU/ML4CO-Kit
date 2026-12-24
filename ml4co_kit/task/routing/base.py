r"""
Base task classes for routing problems (TSP, VRP, etc.).

Provides distance metrics (:class:`DISTANCE_TYPE`, :class:`ROUND_TYPE`,
:class:`DistanceEvaluator`) and :class:`RoutingTaskBase`, which extends
:class:`~ml4co_kit.task.base.TaskBase` with a distance evaluator.
"""

# Copyright (c) 2024 Thinklab@SJTU
# ML4CO-Kit is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import math
import numpy as np
from enum import Enum
from typing import Union
from ml4co_kit.extension.tsplib95 import distances
from ml4co_kit.task.base import TaskBase, TASK_TYPE


class DISTANCE_TYPE(str, Enum):
    """Define the distance types as an enumeration."""

    # Euclidean Distance
    EUC_2D = "EUC_2D" # Euclidean Distance in 2D
    EUC_3D = "EUC_3D" # Euclidean Distance in 3D
    
    # Maximum Distance
    MAX_2D = "MAX_2D" # Maximum Distance in 2D
    MAX_3D = "MAX_3D" # Maximum Distance in 3D
    
    # Manhattan Distance
    MAN_2D = "MAN_2D" # Manhattan Distance in 2D
    MAN_3D = "MAN_3D" # Manhattan Distance in 3D
    
    # Geographical Distance
    GEO = "GEO"       # Latitude/longitude in DDD.MM, integer kilometers
    GEOM = "GEOM"     # Latitude/longitude in decimal degrees, integer meters
    
    # Att Distance
    ATT = "ATT"       # Att Distance


class ROUND_TYPE(str, Enum):
    """Define the rounding types as an enumeration."""
    NO = "no"         # No Rounding
    CEIL = "ceil"     # Ceiling
    FLOOR = "floor"   # Floor
    ROUND = "round"   # Round to Nearest Integer


class DistanceEvaluator(object):
    """Distance evaluator for different distance types."""
    def __init__(
        self,
        distance_type: DISTANCE_TYPE,
        round_type: ROUND_TYPE,
        geo_radius: float = 6378.388
    ):
        # Initialize Attributes
        self.distance_type = distance_type
        self.round_type = round_type
        self.geo_radius = geo_radius
    
    @staticmethod
    def euclidean(start: np.ndarray, end: np.ndarray):
        """Return the Euclidean distance between start and end points."""
        deltas = (e - s for e, s in zip(end, start))
        square_distance = sum(d * d for d in deltas)
        distance = math.sqrt(square_distance)
        return distance
    
    @staticmethod
    def maximum(start: np.ndarray, end: np.ndarray):
        """Return the Maximum distance between start and end points."""
        deltas = (e - s for e, s in zip(end, start))
        distance = max(abs(d) for d in deltas)
        return distance
    
    @staticmethod
    def manhattan(start: np.ndarray, end: np.ndarray):
        """Return the Manhattan distance between start and end points."""
        deltas = (e - s for e, s in zip(end, start))
        distance = sum(abs(d) for d in deltas)
        return distance
    
    @staticmethod
    def att(start: np.ndarray, end: np.ndarray):
        """Return the Att distance between start and end points."""
        deltas = (e - s for e, s in zip(end, start))
        distance = math.sqrt(sum(d * d for d in deltas) / 10)
        distance = math.ceil(distance)
        if distance < math.sqrt(sum(d * d for d in deltas)):
            distance += 1
        return distance
    
    def geographical(self, start: np.ndarray, end: np.ndarray) -> int:
        """Return TSPLIB GEO kilometers for latitude/longitude in DDD.MM."""
        return distances.geographical(start, end, radius=self.geo_radius)

    def geographical_meters(self, start: np.ndarray, end: np.ndarray) -> int:
        """Return GEOM meters for latitude/longitude in decimal degrees."""
        return distances.geographical_meters(start, end, radius=self.geo_radius)

    def round_result(self, distance: float) -> int:
        """Return the rounded distance based on the specified rounding type."""
        if self.round_type == ROUND_TYPE.NO:
            return distance
        elif self.round_type == ROUND_TYPE.CEIL:
            return math.ceil(distance)
        elif self.round_type == ROUND_TYPE.FLOOR:
            return math.floor(distance)
        elif self.round_type == ROUND_TYPE.ROUND:
            return round(distance)
        else:
            raise ValueError(f'Unsupported rounding type: {self.round_type}')
    
    def cal_distance(self, start: np.ndarray, end: np.ndarray) -> float:
        """Return the distance based on the specified distance type."""
        # Check Dimension
        if len(start) != len(end):
            raise ValueError('dimension mismatch between start and end')
        
        # Calculate Distance
        if self.distance_type == DISTANCE_TYPE.EUC_2D:
            distance = self.euclidean(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.EUC_3D:
            distance = self.euclidean(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.MAX_2D:
            distance = self.maximum(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.MAX_3D:
            distance = self.maximum(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.MAN_2D:
            distance = self.manhattan(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.MAN_3D:
            distance = self.manhattan(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.GEO:
            distance = self.geographical(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.GEOM:
            distance = self.geographical_meters(start=start, end=end)
        elif self.distance_type == DISTANCE_TYPE.ATT:
            distance = self.att(start=start, end=end)
        else:
            raise ValueError(f'Unsupported distance type: {self.distance_type}')

        # Return Rounded Distance
        return self.round_result(distance=distance)

    def cal_dist_matrix(self, coords: np.ndarray) -> np.ndarray:
        """Calculate the distance matrix for the given coordinates."""
        # Calculate Distance Matrix
        if self.distance_type in [DISTANCE_TYPE.EUC_2D, DISTANCE_TYPE.EUC_3D]:
            diff = np.expand_dims(coords, 0) - np.expand_dims(coords, 1)
            dists = np.sqrt(np.sum(diff ** 2, axis=-1))
        elif self.distance_type in [DISTANCE_TYPE.MAX_2D, DISTANCE_TYPE.MAX_3D]:
            diff = np.expand_dims(coords, 0) - np.expand_dims(coords, 1)
            dists = np.max(np.abs(diff), axis=-1)
        elif self.distance_type in [DISTANCE_TYPE.MAN_2D, DISTANCE_TYPE.MAN_3D]:
            diff = np.expand_dims(coords, 0) - np.expand_dims(coords, 1)
            dists = np.sum(np.abs(diff), axis=-1)
        elif self.distance_type in [DISTANCE_TYPE.GEO, DISTANCE_TYPE.GEOM, DISTANCE_TYPE.ATT]:
            dists = np.zeros((coords.shape[0], coords.shape[0]))
            for i in range(coords.shape[0]):
                for j in range(i + 1, coords.shape[0]):
                    dists[i, j] = self.cal_distance(coords[i], coords[j])
                    dists[j, i] = dists[i, j]
        else:
            raise ValueError(f'Unsupported distance type: {self.distance_type}')

        # Apply Rounding if Needed
        if self.round_type != ROUND_TYPE.NO:
            if self.round_type == ROUND_TYPE.CEIL:
                dists = np.ceil(dists)
            elif self.round_type == ROUND_TYPE.FLOOR:
                dists = np.floor(dists)
            elif self.round_type == ROUND_TYPE.ROUND:
                dists = np.round(dists)
            else:
                raise ValueError(f'Unsupported rounding type: {self.round_type}')

        # Return Distance Matrix
        return dists


class RoutingTaskBase(TaskBase):
    r"""Base class for routing tasks defined on node coordinates.

    Parameters
    ----------
    task_type : TASK_TYPE
        Routing problem type.
    minimize : bool
        Whether route cost is minimized.
    distance_type : DISTANCE_TYPE
        Edge weight metric (e.g. ``EUC_2D``).
    round_type : ROUND_TYPE
        Rounding applied to computed distances.
    precision : np.float32 or np.float64, optional
        Floating dtype. Default is ``np.float32``.

    Attributes
    ----------
    distance_type : DISTANCE_TYPE
        Selected distance metric.
    dist_eval : DistanceEvaluator
        Callable distance engine shared by subclasses.
    """
    
    def __init__(
        self, 
        task_type: TASK_TYPE, 
        minimize: bool,
        distance_type: DISTANCE_TYPE, 
        round_type: ROUND_TYPE,
        precision: Union[np.float32, np.float64] = np.float32
    ):
        # Super Initialization
        super(RoutingTaskBase, self).__init__(
            task_type=task_type, 
            minimize=minimize,
            precision=precision
        )
        
        # Initialize Attributes
        self.distance_type = distance_type
        self.dist_eval = DistanceEvaluator(
            distance_type=distance_type, round_type=round_type
        )