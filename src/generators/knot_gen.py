import numpy as np
from typing import Tuple, List, Dict

class MultiLoopGenerator:
    """
    Procedural 3D Multi-loop Unlink generator.
    Utilizes "Global Space Deformation" technology.
    V2 Update: The generated vertices are currently Type 1 Control Points, used for subsequent flexible spline curve interpolation.
    """
    def __init__(self, seed: int = None):
        if seed is not None:
            np.random.seed(seed)

    def generate_task(self, num_loops: int = 2, nodes_per_loop: int = 8, complexity: int = 1) -> Tuple[np.ndarray, List[Tuple[int, int]], Dict[int, str]]:
        """
        :param num_loops: The number of independent loops.
        :param nodes_per_loop: The number of Type 1 control points. In the V2 flexible architecture, it is recommended to keep this between 8 and 12 to reduce the AI's cognitive load.
        :param complexity: The number of times space is kneaded/deformed.
        """
        all_control_points = []
        all_edges = []
        node_labels = {}
        current_node_idx = 0

        # ==========================================
        # Step 1: Initial state - Absolutely separated pancake stacking
        # ==========================================
        for i in range(num_loops):
            loop_name = f"Loop_{chr(65 + i)}"
            theta = np.linspace(0, 2 * np.pi, nodes_per_loop, endpoint=False)
            
            # All loops have the same radius but are perfectly staggered along the Z-axis (e.g., Z = -4, 0, 4)
            r = 6.0
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            z = np.full_like(x, (i - (num_loops // 2)) * 4.0)

            # The vertices here now represent Control Points
            control_points = np.vstack((x, y, z)).T
            all_control_points.append(control_points)

            # Establish topological connection edges and labels between control points
            for j in range(nodes_per_loop):
                u = current_node_idx + j
                v = current_node_idx + ((j + 1) % nodes_per_loop)
                all_edges.append((u, v))
                node_labels[u] = loop_name
            
            current_node_idx += nodes_per_loop

        # Merge all control points into a large matrix (N, 3) to facilitate global spatial operations
        V = np.vstack(all_control_points)

        # ==========================================
        # Step 2: Kneading the Space
        # Change the position of the control skeleton. Due to the reduced number of points, the deformed skeleton will appear as a sharper polygon.
        # These sharp angles will be smoothed out by the Spline engine in Phase 2.
        # ==========================================
        for _ in range(complexity):
            # 1. Spatial wave folding
            vx = np.sin(V[:, 1] * 0.4 + np.random.uniform(0, np.pi)) * 3.0
            vy = np.cos(V[:, 2] * 0.4 + np.random.uniform(0, np.pi)) * 3.0
            vz = np.sin(V[:, 0] * 0.4 + np.random.uniform(0, np.pi)) * 4.0
            
            V[:, 0] += vx
            V[:, 1] += vy
            V[:, 2] += vz

            # 2. Twist space like wringing a towel
            angle_y = V[:, 0] * 0.25
            new_x = V[:, 0] * np.cos(angle_y) - V[:, 2] * np.sin(angle_y)
            new_z = V[:, 0] * np.sin(angle_y) + V[:, 2] * np.cos(angle_y)
            V[:, 0] = new_x
            V[:, 2] = new_z

            # Twist around the Z-axis
            angle_z = V[:, 2] * 0.3
            new_x = V[:, 0] * np.cos(angle_z) - V[:, 1] * np.sin(angle_z)
            new_y = V[:, 0] * np.sin(angle_z) + V[:, 1] * np.cos(angle_z)
            V[:, 0] = new_x
            V[:, 1] = new_y

        # ==========================================
        # Step 3: Center the world coordinates
        # ==========================================
        V -= np.mean(V, axis=0)

        return V, all_edges, node_labels