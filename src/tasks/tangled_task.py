import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from typing import Dict, Any, Tuple

# Import the abstract interface
from src.core.interfaces import BaseCognitiveTask

# Import domain-specific engines
from src.generators.knot_gen import MultiLoopGenerator
from src.core.state import CoreWorldState
from src.core.geometry import SplineGeometryEngine
from src.observation.raycaster import Raycaster2D
from src.agents.actions import ActionHandler

class HeadlessVisualizer:
    """Helper class for generating 3D/2D topological projections."""
    def __init__(self):
        self.geo_engine = SplineGeometryEngine(resolution=20)
        self.raycaster = Raycaster2D(resolution=20)

    def save_step_image(self, world: CoreWorldState, filepath: str, step: int, current_crossings: int):
        fig = plt.figure(figsize=(14, 6))
        fig.suptitle(f"Step {step} | Remaining Crossings: {current_crossings}", fontsize=16)
        
        loops = {}
        for idx, label in world.node_labels.items():
            if label not in loops: loops[label] = []
            loops[label].append(world.control_points[idx])

        color_map = {"Loop_A": "red", "Loop_B": "blue", "Loop_C": "green"}

        # 3D View
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.set_title("3D Spline View")
        max_range = np.max(np.abs(world.control_points)) + 2
        ax1.set_xlim([-max_range, max_range]); ax1.set_ylim([-max_range, max_range]); ax1.set_zlim([-max_range, max_range])

        for label, pts in loops.items():
            pts_arr = np.array(pts)
            curve = self.geo_engine.compute_closed_loop_spline(pts_arr)
            curve = np.vstack((curve, curve[:1]))
            c = color_map.get(label, "black")
            for i in range(len(curve) - 1):
                ax1.plot(curve[i:i+2, 0], curve[i:i+2, 1], curve[i:i+2, 2], color=c, linewidth=3.0)
            ax1.scatter(pts_arr[:, 0], pts_arr[:, 1], pts_arr[:, 2], s=40, c='black', zorder=5)

        # 2D View
        ax2 = fig.add_subplot(122)
        ax2.set_title("2D Agent Observation")
        ax2.set_aspect('equal')

        for label, pts in loops.items():
            pts_arr = np.array(pts)
            curve = self.geo_engine.compute_closed_loop_spline(pts_arr)
            curve = np.vstack((curve, curve[:1]))
            ax2.plot(curve[:, 0], curve[:, 1], linewidth=2.5, alpha=0.7, color=color_map.get(label, "black"))
            ax2.scatter(pts_arr[:, 0], pts_arr[:, 1], s=30, c='black', zorder=5)

        obs = self.raycaster.get_observation(world)
        for cross in obs["crossings"]:
            ix, iy = cross["location_2d"]
            ax2.scatter(ix, iy, c='magenta', marker='x', s=100, zorder=10)
            ax2.text(ix + 0.3, iy + 0.3, cross["crossing_id"], color='darkred', fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)


class TangledCognitiveTask(BaseCognitiveTask):
    """
    Concrete implementation of the 'Tangled' topological micro-world.
    Designed to measure Executive Functions (Planning, Inhibitory Control, Working Memory).
    """
    
    SYSTEM_INSTRUCTION = """
You are an advanced topological AI agent. Your task is to untangle a complex 3D knot (an Unlink) using 2D observation data.

[ULTIMATE VICTORY CONDITION: 3D Convex Hull Separation]
Your true goal is to completely separate the loops in 3D space. The environment evaluates your success using a strict "3D Convex Hull Collision" check.
This means imagine a shrink-wrapped solid volume (a convex hull) around each loop. You only win if these 3D solid volumes DO NOT overlap at all!
- Reducing "total_crossings" to 0 is just the first step.
- After crossings are 0, you MUST actively pull the loops far apart from each other. 
- You can separate them horizontally (using +X, -X, +Y, -Y) or vertically (pulling one loop very high up using +Z, and pushing another down using -Z).

[V2 Physics Engine & Tools]
1. move_node(node_id, delta_xyz):
   - Moves a specific Control Node by a relative 3D vector [dx, dy, dz].
   - Z-axis is crucial: Pulling a node UP (+Z) lifts it over obstacles; pushing it DOWN (-Z) pushes it under. Recommended displacement step is between 3.0 to 10.0 units.

[Pro Tip for Spatial Reasoning]
- If a crossing is very close to a specific node (e.g., ratio is 0.15 to node_13), pull that node AWAY from the crossing and UP/DOWN to extract it.
- Once top-down crossings are 0, do not stop! Pick one loop and move all its nodes +15.0 in the Z direction, or far away in the X direction, to clear the Convex Hull collision!

You MUST output your decision in this EXACT JSON format:
{
    "thought_process": "Crossings are 0, but the loops might still be too close (convex hulls overlapping). I will pull node_5 and the rest of Loop_A high UP (+Z) to clear the 3D collision.",
    "tool_name": "move_node",
    "kwargs": {
        "node_id": 5,
        "delta_xyz": [0.0, 0.0, 15.0]
    }
}
"""

    def __init__(self, difficulty: dict = None):
        self.world = None
        self.action_handler = None
        self.raycaster = None
        self.visualizer = None
        self.current_crossings = 0
        self.seed = 42
        
        self.difficulty_params = difficulty or {}
        
        nl = self.difficulty_params.get("num_loops", 2)
        npl = self.difficulty_params.get("nodes_per_loop", 8)
        comp = self.difficulty_params.get("complexity", 2)
        self.name = f"DIFFICULTY({nl},{npl},{comp})"

    def reset(self, difficulty: dict, seed: int, output_dir: str) -> Tuple[str, Dict[str, Any], str, int]:
        self.difficulty_params = difficulty
        self.seed = seed
        
        nl = difficulty.get("num_loops", 2)
        npl = difficulty.get("nodes_per_loop", 8)
        comp = difficulty.get("complexity", 2) 
        
        self.name = f"DIFFICULTY({nl},{npl},{comp})"
        
        generator = MultiLoopGenerator(seed=self.seed)
        points, edges, labels = generator.generate_task(num_loops=nl, nodes_per_loop=npl, complexity=comp)
        
        self.world = CoreWorldState(points, edges, labels)
        self.action_handler = ActionHandler(ideal_length=5.0, max_iterations=5)
        self.raycaster = Raycaster2D(resolution=20)
        self.visualizer = HeadlessVisualizer()
        
        obs_data = self.raycaster.get_observation(self.world)
        self.current_crossings = obs_data['total_crossings']
        
        init_img_path = os.path.join(output_dir, "step_0.png")
        self.visualizer.save_step_image(self.world, init_img_path, 0, self.current_crossings)
        
        return self.SYSTEM_INSTRUCTION.strip(), obs_data, init_img_path, self.current_crossings
    def step(self, action: Dict[str, Any], step_count: int, output_dir: str) -> Tuple[str, Dict[str, Any], bool, str, int]:
        kwargs = action.get('kwargs', {})
        node_id = kwargs.get("node_id")
        delta_xyz = kwargs.get("delta_xyz")
        
        if node_id is None or node_id >= len(self.world.control_points) or node_id < 0:
            raise ValueError(f"Invalid node_id: {node_id}")
        if delta_xyz is None or len(delta_xyz) != 3:
            raise ValueError(f"Invalid delta_xyz: {delta_xyz}")

        target_pos = self.world.control_points[node_id] + np.array(delta_xyz, dtype=float)
        action_cmd = {"action": "move_node", "node_id": node_id, "position": target_pos.tolist()}
        
        self.action_handler.execute_action(self.world, action_cmd)
        
        new_obs_data = self.raycaster.get_observation(self.world)
        new_crossings = new_obs_data['total_crossings']
        
        img_path = os.path.join(output_dir, f"step_{step_count}.png")
        self.visualizer.save_step_image(self.world, img_path, step_count, new_crossings)
        
        is_success = self._check_convex_hull_victory()
        
        crossings_diff = new_crossings - self.current_crossings
        if crossings_diff < 0: 
            feedback_msg = f"System Feedback: Great job! Reduced crossings by {abs(crossings_diff)}."
        elif crossings_diff > 0: 
            feedback_msg = f"System Feedback: Warning! Increased crossings by {crossings_diff}."
        else: 
            feedback_msg = "System Feedback: No change in crossings."
            
        self.current_crossings = new_crossings
        
        return feedback_msg, new_obs_data, is_success, img_path, self.current_crossings

    def get_task_meta(self) -> Dict[str, Any]:
        return {
            "Task_Name": "Tangled: Topological Micro-World",
            "Target_Faculty": "Executive Functions",
            "difficulty_str": self.name,  
            "Total_Control_Nodes": len(self.world.control_points) if self.world else 0
        }

    def _check_convex_hull_victory(self) -> bool:
        loops_pts = {}
        for idx, label in self.world.node_labels.items():
            if label not in loops_pts: loops_pts[label] = []
            loops_pts[label].append(self.world.control_points[idx])
            
        point_clouds = []
        for label, pts in loops_pts.items():
            pts_arr = np.array(pts)
            curve = self.visualizer.geo_engine.compute_closed_loop_spline(pts_arr)
            point_clouds.append(curve)
            
        for i in range(len(point_clouds)):
            for j in range(i+1, len(point_clouds)):
                points1 = point_clouds[i]
                points2 = point_clouds[j]
                
                N, M = len(points1), len(points2)
                A_ub = np.zeros((N + M, 4))
                b_ub = -np.ones(N + M)
                
                A_ub[:N, :3] = points1
                A_ub[:N, 3] = 1
                A_ub[N:, :3] = -points2
                A_ub[N:, 3] = -1
                
                bounds = [(None, None)] * 4
                c = np.zeros(4)
                
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
                
                if not res.success:
                    return False 
                    
        return True