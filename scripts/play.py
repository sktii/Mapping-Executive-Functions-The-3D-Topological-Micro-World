import sys
import os
import matplotlib.pyplot as plt

# Ensure the src directory can be read
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.generators.knot_gen import MultiLoopGenerator
from src.core.state import CoreWorldState
from src.observation.raycaster import Raycaster2D
from src.agents.actions import ActionProcessor

def show_view(world: CoreWorldState, obs_data: dict):
    """Pop up the visualization window (close the window to continue entering commands)"""
    fig = plt.figure(figsize=(14, 7))
    color_map = {"Loop_A": "red", "Loop_B": "blue"}
    
    # --- 3D God's Eye View ---
    ax3d = fig.add_subplot(121, projection='3d')
    ax3d.set_title("Absolute 3D Truth (Cheat View)")
    xs, ys, zs = world.vertices[:, 0], world.vertices[:, 1], world.vertices[:, 2]
    
    for i, j in world.edges:
        loop_name = world.node_labels[i]
        c = color_map.get(loop_name, "black")
        ax3d.plot([xs[i], xs[j]], [ys[i], ys[j]], [zs[i], zs[j]], color=c, lw=2)
        
    for i in range(world.num_nodes):
        loop_name = world.node_labels[i]
        c = color_map.get(loop_name, "black")
        ax3d.scatter(xs[i], ys[i], zs[i], color=c, s=30)
        ax3d.text(xs[i], ys[i], zs[i], f'{i}', color='black', fontsize=8)

    # --- 2D AI View ---
    ax2d = fig.add_subplot(122)
    ax2d.set_title(f"2D Projection (Crossings: {obs_data['total_crossings']})")
    
    for i, j in world.edges:
        loop_name = world.node_labels[i]
        c = color_map.get(loop_name, "black")
        ax2d.plot([xs[i], xs[j]], [ys[i], ys[j]], color=c, lw=2)
        
    for i in range(world.num_nodes):
        loop_name = world.node_labels[i]
        c = color_map.get(loop_name, "black")
        ax2d.scatter(xs[i], ys[i], color=c, s=30)
        ax2d.text(xs[i], ys[i], f'{i}', color='black', fontsize=8)

    for crossing in obs_data['crossings']:
        cx, cy = crossing['coordinates_2d']
        ax2d.scatter(cx, cy, color='gold', marker='*', s=150, edgecolors='black', zorder=5)
        
    ax2d.set_aspect('equal')
    ax2d.grid(True)
    plt.tight_layout()
    plt.show()

def main():
    print("🌟 Welcome to the Tangled Topology Sandbox 🌟")
    print("Generating world...")
    
    # Difficulty setting: 2 loops, 10 nodes each, kneaded 1 time (suitable for human manual testing)
    generator = MultiLoopGenerator(seed=100)
    vertices, edges, labels = generator.generate_task(num_loops=2, nodes_per_loop=10, complexity=1)
    world = CoreWorldState(vertices, edges, labels)
    
    processor = ActionProcessor(world, max_edge_length=15.0)
    raycaster = Raycaster2D()
    
    step_count = 0

    while True:
        # 1. Get current observation state
        obs = raycaster.get_observation(world)
        crossings = obs['total_crossings']
        
        print(f"\n--- [Round {step_count}] Remaining crossings: {crossings} ---")
        
        # Victory condition check
        if crossings == 0:
            print("🎉 Congratulations! You have successfully untangled all knots! Mission accomplished! 🎉")
            show_view(world, obs)
            break

        # 2. Display operation menu
        print("Available commands:")
        print("  v             -> Open visualization window (see what it looks like now)")
        print("  m <id> <axis> <direction> <distance> -> Move node (e.g., m 5 X + 1.5)")
        print("  r <axis> <angle> -> Rotate camera (e.g., r Z 90)")
        print("