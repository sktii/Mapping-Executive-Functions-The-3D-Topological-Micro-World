import numpy as np
from typing import List

class SplineGeometryEngine:
    """
    V2 Geometry Rendering Engine: Responsible for converting Type 1 sparse 
    control points into smooth Catmull-Rom Spline high-resolution curves.
    """
    def __init__(self, resolution: int = 20):
        """
        :param resolution: The number of high-density sampling points to interpolate 
                           between every two control points. The default value of 20 
                           provides very smooth visuals and high precision for intersection detection.
        """
        self.resolution = resolution
        # Pre-compute the polynomial matrices for t to accelerate subsequent calculations
        # t ranges from 0 to 1
        self.t_values = np.linspace(0, 1, self.resolution, endpoint=False)
        self.t_sq = self.t_values ** 2
        self.t_cu = self.t_values ** 3

    def compute_closed_loop_spline(self, control_points: np.ndarray) -> np.ndarray:
        """
        Computes the Catmull-Rom spline curve for a single closed loop.
        
        :param control_points: (N, 3) matrix of control points
        :return: (N * resolution, 3) high-resolution curve points
        """
        num_points = len(control_points)
        high_res_curve = []

        # Since it is a closed knot, we need to handle circular indexing connecting head and tail
        for i in range(num_points):
            # Retrieve the 4 adjacent control points (P0, P1, P2, P3)
            # P1 is the current start point, P2 is the current end point; P0 and P3 are used to compute tangents
            p0 = control_points[(i - 1) % num_points]
            p1 = control_points[i]
            p2 = control_points[(i + 1) % num_points]
            p3 = control_points[(i + 2) % num_points]

            # Catmull-Rom Spline matrix operations (computed simultaneously for X, Y, Z axes)
            # Formula: P(t) = 0.5 * (2*P1 + (-P0 + P2)*t + (2*P0 - 5*P1 + 4*P2 - P3)*t^2 + (-P0 + 3*P1 - 3*P2 + P3)*t^3)
            
            term1 = 2 * p1
            term2 = (-p0 + p2)
            term3 = (2 * p0 - 5 * p1 + 4 * p2 - p3)
            term4 = (-p0 + 3 * p1 - 3 * p2 + p3)

            # Utilize broadcasting to quickly generate the points for this segment
            # Reshape to (resolution, 1) to multiply with the (3,) vectors
            t_vec = self.t_values[:, np.newaxis]
            t_sq_vec = self.t_sq[:, np.newaxis]
            t_cu_vec = self.t_cu[:, np.newaxis]

            segment_points = 0.5 * (
                term1 + 
                term2 * t_vec + 
                term3 * t_sq_vec + 
                term4 * t_cu_vec
            )
            
            high_res_curve.append(segment_points)

        # Merge all segments into a single continuous curve
        return np.vstack(high_res_curve)

    def generate_all_curves(self, all_control_points: List[np.ndarray]) -> List[np.ndarray]:
        """
        Processes all loops within the entire world state.
        """
        return [self.compute_closed_loop_spline(points) for points in all_control_points]