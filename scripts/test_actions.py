import sys
import os
import numpy as np

# Ensure the src directory can be read
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.core.state import CoreWorldState
from src.agents.actions import ActionProcessor

def run_tests():
    print("=== Starting API Action Processor Tests ===\n")

    # 1. Manually create an extremely simple world: three nodes in a straight line
    # Node_0: (0, 0, 0)
    # Node_1: (2, 0, 0)
    # Node_2: (4, 0, 0)
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0]
    ])
    edges = [(0, 1), (1, 2)]
    labels = {0: "Loop_A", 1: "Loop_A", 2: "Loop_A"}
    
    world = CoreWorldState(vertices, edges, labels)
    
    # 2. Initialize the action processor (set maximum allowed edge length to 3.0)
    processor = ActionProcessor(world, max_edge_length=3.0)
    
    # ==========================================
    # Test Case A: Valid minor movement
    # ==========================================
    print("👉 Test A: Legally move Node_1 along the positive Y-axis by 1.0")
    result_A = processor.process_tool_call("move_node", {
        "node_id": 1, "axis": "Y", "direction": "+", "distance": 1.0
    })
    print(f"Result: {result_A}")
    print(f"Node_1 new coordinates: {world.vertices[1]}") # Expected: [2.0, 1.0, 0.0]
    print("-" * 40)

    # ==========================================
    # Test Case B: Trigger Spring Tension limit
    # ==========================================
    print("👉 Test B: Excessive stretch! Yank Node_1 along the Y-axis by another 10.0 (Expected to fail)")
    result_B = processor.process_tool_call("move_node", {
        "node_id": 1, "axis": "Y", "direction": "+", "distance": 10.0
    })
    print(f"Result: {result_B}")
    print(f"Are Node_1 coordinates reverted: {world.vertices[1]}") # Expected to remain: [2.0, 1.0, 0.0]
    print("-" * 40)

    # ==========================================
    # Test Case C: Rotate camera and move again (Confirm correct coordinate system transformation)
    # ==========================================
    print("👉 Test C: Rotate the camera 90 degrees around the Z-axis, then move Node_1 towards the screen's 'positive X-axis'")
    # After rotating 90 degrees, the screen's X-axis actually corresponds to the world's Y-axis
    processor.process_tool_call("rotate_camera", {"axis": "Z", "angle_degrees": 90})
    
    result_C = processor.process_tool_call("move_node", {
        "node_id": 1, "axis": "X", "direction": "+", "distance": 1.0
    })
    print(f"Result: {result_C}")
    print(f"Node_1 final world coordinates: {world.vertices[1]}") 
    # Expected: It will increase along the world's Y-axis (because the view rotated 90 degrees)
    print("-" * 40)

if __name__ == "__main__":
    run_tests()