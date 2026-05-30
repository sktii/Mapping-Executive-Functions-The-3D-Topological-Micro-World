import numpy as np
from typing import List, Tuple, Dict

class CoreWorldState:
    """
    Maintains the 3D absolute ground truth state of the knot/tangle. Completely hidden from the LLM.
    V2 Update: This only maintains the coordinates and topological relationships of Type 1 Control Points.
    """
    def __init__(self, control_points: np.ndarray, edges: List[Tuple[int, int]], node_labels: Dict[int, str]):
        # control_points shape: (N, 3), storing [x, y, z]
        self.control_points = control_points.astype(float)
        self.edges = edges
        self.node_labels = node_labels
        self.num_nodes = len(control_points)
        
    def get_true_state(self) -> dict:
        return {
            "control_points": self.control_points.tolist(),
            "edges": self.edges,
            "node_labels": self.node_labels
        }