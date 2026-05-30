import numpy as np
from typing import List, Dict, Any, Tuple
from collections import defaultdict
from src.core.state import CoreWorldState
from src.core.geometry import SplineGeometryEngine

class Raycaster2D:
    """
    V2 Observer: A highly structured observation engine designed for POMDP agents.
    Reduces the dimensionality of 3D flexible spline curves and outputs a JSON containing "node groupings" and "precise force application point distance ratios".
    """
    def __init__(self, resolution: int = 20):
        self.geometry_engine = SplineGeometryEngine(resolution=resolution)
        self.resolution = resolution

    def _get_2d_intersection(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> Tuple[float, float, float, float]:
        """Solve 2D intersections using Cramer's rule, including AABB pre-checks and endpoint false-positive prevention."""
        # AABB bounding box acceleration
        if (min(p1[0], p2[0]) > max(p3[0], p4[0]) or max(p1[0], p2[0]) < min(p3[0], p4[0]) or 
            min(p1[1], p2[1]) > max(p3[1], p4[1]) or max(p1[1], p2[1]) < min(p3[1], p4[1])):
            return None

        x1, y1 = p1[0], p1[1]; x2, y2 = p2[0], p2[1]
        x3, y3 = p3[0], p3[1]; x4, y4 = p4[0], p4[1]

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-8: return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den

        # Eps ensures filtering out false intersections caused by shared control points (only taking intersections strictly within the segments)
        eps = 1e-4
        if eps < t < 1 - eps and eps < u < 1 - eps:
            return x1 + t * (x2 - x1), y1 + t * (y2 - y1), t, u
        return None

    def get_observation(self, world: CoreWorldState) -> Dict[str, Any]:
        """
        Scan for topological intersections and output a JSON structure optimized specifically for LLM strategic reasoning.
        """
        crossings = []
        crossing_id_counter = 1
        control_points = world.control_points

        # 1. Classify nodes according to Loops (replacing the previously scattered base_nodes)
        loops_indices = defaultdict(list)
        for idx in range(len(control_points)):
            loops_indices[world.node_labels[idx]].append(idx)

        edge_segments = []
        
        # 2. Generate high-density micro-segments for each independent loop and map them to the original control points
        for label, indices in loops_indices.items():
            pts_arr = control_points[indices]
            loop_curve = self.geometry_engine.compute_closed_loop_spline(pts_arr)
            # Force physically closed curves, eliminating ghost intersections caused by unjoined array heads and tails
            loop_curve = np.vstack((loop_curve, loop_curve[:1]))
            
            for i, u_node in enumerate(indices):
                v_node = indices[(i + 1) % len(indices)]
                start_idx = i * self.resolution
                segment_pts = loop_curve[start_idx : start_idx + self.resolution + 1]
                    
                edge_segments.append({
                    "base_nodes": [int(u_node), int(v_node)],
                    "belongs_to": label,
                    "points": segment_pts
                })

        found_crossings_locations = []
        MERGE_DIST_SQ = 0.05 ** 2  # Spatial deduplication distance threshold

        # 3. Execute intersection scanning
        for i in range(len(edge_segments)):
            for j in range(i, len(edge_segments)):
                seg1 = edge_segments[i]
                seg2 = edge_segments[j]
                pts1 = seg1["points"]
                pts2 = seg2["points"]

                for k in range(len(pts1) - 1):
                    start_m = k + 1 if i == j else 0
                    for m in range(start_m, len(pts2) - 1):
                        if i == j and k == m: continue

                        intersection = self._get_2d_intersection(pts1[k], pts1[k+1], pts2[m], pts2[m+1])
                        
                        if intersection:
                            ix, iy, t, u = intersection
                            
                            # Spatial deduplication (merge noise intersections that are too close)
                            is_dup = any((loc[0]-ix)**2 + (loc[1]-iy)**2 < MERGE_DIST_SQ for loc in found_crossings_locations)
                            if is_dup: continue
                            found_crossings_locations.append((ix, iy))

                            # ==========================================
                            # Core calculation: Convert the ratios of micro-segments (t, u) 
                            # into Macro Ratios between two control points
                            # ==========================================
                            macro_t = (k + t) / self.resolution
                            macro_u = (m + u) / self.resolution

                            # Calculate 3D Z-axis depth to determine which is on top and which is underneath
                            z1 = pts1[k][2] + t * (pts1[k+1][2] - pts1[k][2])
                            z2 = pts2[m][2] + u * (pts2[m+1][2] - pts2[m][2])
                            
                            nodes_1 = seg1["base_nodes"]
                            nodes_2 = seg2["base_nodes"]
                            
                            # Prepare to assemble LLM-friendly information blocks
                            info1 = {
                                "belongs_to": seg1["belongs_to"],
                                "segment": nodes_1,
                                "distance_ratio": {
                                    f"to_node_{nodes_1[0]}": round(macro_t, 2),
                                    f"to_node_{nodes_1[1]}": round(1.0 - macro_t, 2)
                                }
                            }
                            
                            info2 = {
                                "belongs_to": seg2["belongs_to"],
                                "segment": nodes_2,
                                "distance_ratio": {
                                    f"to_node_{nodes_2[0]}": round(macro_u, 2),
                                    f"to_node_{nodes_2[1]}": round(1.0 - macro_u, 2)
                                }
                            }

                            if z1 > z2:
                                over_info, under_info = info1, info2
                            else:
                                over_info, under_info = info2, info1

                            crossings.append({
                                "crossing_id": f"X_{crossing_id_counter:03d}",
                                "location_2d": [round(ix, 3), round(iy, 3)],
                                "over_curve": over_info,
                                "under_curve": under_info
                            })
                            crossing_id_counter += 1

        # 4. Return the final structured JSON observation data
        return {
            "total_crossings": len(crossings),
            "nodes_by_loop": dict(loops_indices),
            "crossings": crossings
        }