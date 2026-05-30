import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from collections import defaultdict

from src.generators.knot_gen import MultiLoopGenerator
from src.core.state import CoreWorldState
from src.core.geometry import SplineGeometryEngine
from src.observation.raycaster import Raycaster2D

class KnotVisualizer:
    def __init__(self):
        self.geo_engine = SplineGeometryEngine(resolution=20)
        self.raycaster = Raycaster2D(resolution=20)

    def visualize_state(self, world: CoreWorldState):
        fig = plt.figure(figsize=(14, 6))
        
        loops = defaultdict(list)
        for idx, label in world.node_labels.items():
            loops[label].append(world.control_points[idx])

        color_map = {"Loop_A": "red", "Loop_B": "blue", "Loop_C": "green"}

        # --- Left Plot: 3D Smooth Spline Curve ---
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.set_title("V2 3D Smooth Spline (Perfect Depth)")
        max_range = np.max(np.abs(world.control_points)) + 2
        ax1.set_xlim([-max_range, max_range]); ax1.set_ylim([-max_range, max_range]); ax1.set_zlim([-max_range, max_range])

        for label, pts in loops.items():
            pts_arr = np.array(pts)
            curve = self.geo_engine.compute_closed_loop_spline(pts_arr)
            # 💡 [Key Fix 1] Close the visual curve to eliminate ghost intersections
            curve = np.vstack((curve, curve[:1]))
            c = color_map.get(label, "black")
            
            # 💡 [Key Fix 2] Chop long lines into independent micro-segments for drawing, 
            # forcing the 3D engine to perform precise dynamic depth occlusion (Painter's Algorithm)
            for i in range(len(curve) - 1):
                ax1.plot(curve[i:i+2, 0], curve[i:i+2, 1], curve[i:i+2, 2], color=c, linewidth=3.5)
            
            ax1.scatter(pts_arr[:, 0], pts_arr[:, 1], pts_arr[:, 2], s=50, c='black', zorder=5)

        # --- Right Plot: 2D Observation View ---
        ax2 = fig.add_subplot(122)
        ax2.set_title("2D AI Observation")
        ax2.set_aspect('equal')

        for label, pts in loops.items():
            pts_arr = np.array(pts)
            curve = self.geo_engine.compute_closed_loop_spline(pts_arr)
            curve = np.vstack((curve, curve[:1]))
            ax2.plot(curve[:, 0], curve[:, 1], linewidth=2.5, alpha=0.7, color=color_map.get(label, "black"))
            ax2.scatter(pts_arr[:, 0], pts_arr[:, 1], s=40, c='black', zorder=5)

        obs = self.raycaster.get_observation(world)
        print(f"\n[Observer Report] Found a total of {obs['total_crossings']} topological intersections.")
        print(json.dumps(obs, indent=2, ensure_ascii=False))
        
        for cross in obs["crossings"]:
            ix, iy = cross["location_2d"]
            ax2.scatter(ix, iy, c='magenta', marker='x', s=120, zorder=10)
            ax2.text(ix + 0.3, iy + 0.3, cross["crossing_id"], color='darkred', fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    gen = MultiLoopGenerator(seed=10)
    points, edges, labels = gen.generate_task(num_loops=2, nodes_per_loop=4, complexity=1)
    world = CoreWorldState(points, edges, labels)

    viz = KnotVisualizer()
    viz.visualize_state(world)