import numpy as np
from typing import Dict, Any
from src.core.state import CoreWorldState

class ActionHandler:
    """
    V2 Action Executor: Handles AI operations on Type 1 control points.
    Introduces a "Spring Traction" mechanism, replacing the rigid body fracture errors of V1.
    """
    def __init__(self, ideal_length: float = 4.0, max_iterations: int = 5):
        """
        :param ideal_length: The ideal spring length between control points. Traction occurs when this length is exceeded.
        :param max_iterations: The number of iterations for traction force calculation. Higher values result in further and smoother linkage transmission.
        """
        self.ideal_length = ideal_length
        self.max_iterations = max_iterations

    def execute_action(self, world: CoreWorldState, action: Dict[str, Any]) -> Dict[str, Any]:
        """ Parses and executes the action commands sent by the AI. """
        action_type = action.get("action")
        
        if action_type == "move_node":
            return self._handle_move_node(world, action)
        # Can be expanded with other actions, such as rotate_view, etc.
        else:
            return {"status": "error", "message": f"Unknown action type: {action_type}"}

    def _handle_move_node(self, world: CoreWorldState, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handles control point movement. Allows the AI to drag freely, and the system automatically takes over the traction physics of adjacent points.
        """
        node_id = action.get("node_id")
        new_pos = action.get("position")  # Expected format: [x, y, z]

        if node_id is None or new_pos is None:
            return {"status": "error", "message": "move_node action is missing node_id or position parameters"}

        if node_id < 0 or node_id >= world.num_nodes:
            return {"status": "error", "message": f"Invalid node ID: {node_id}"}

        # 1. Directly teleport the target control point to the new position specified by the AI
        target_pos = np.array(new_pos, dtype=float)
        world.control_points[node_id] = target_pos

        # 2. Trigger Spring Relaxation
        # Let the rest of the rope conform to this pulling action
        self._apply_spring_relaxation(world, fixed_node=node_id)

        return {
            "status": "success", 
            "message": f"Control point {node_id} moved successfully, triggering physical traction linkage for adjacent points."
        }

    def _apply_spring_relaxation(self, world: CoreWorldState, fixed_node: int):
        """
        Uses an Iterative Constraint Solver to simulate rope traction.
        The target point grabbed by the AI (fixed_node) remains pinned during this process, while other points slide passively.
        """
        points = world.control_points
        edges = world.edges

        # Multiple iterations allow traction to propagate along the entire rope
        for _ in range(self.max_iterations):
            for u, v in edges:
                p_u = points[u]
                p_v = points[v]
                
                diff = p_v - p_u
                dist = np.linalg.norm(diff)
                
                # If the distance between two control points is pulled too far, cohesive traction is generated
                if dist > self.ideal_length:
                    # Calculate the displacement required for correction
                    correction_mag = dist - self.ideal_length
                    correction_vec = (diff / dist) * correction_mag * 0.5  # Both ends retreat by half the distance

                    if u == fixed_node:
                        # u is the point firmly grabbed by the AI, so only v will be pulled over 100%
                        points[v] -= correction_vec * 2
                    elif v == fixed_node:
                        # v is the point firmly grabbed by the AI, so only u will be pulled over 100%
                        points[u] += correction_vec * 2
                    else:
                        # Neither is the force application point, evenly share the traction force
                        points[u] += correction_vec
                        points[v] -= correction_vec