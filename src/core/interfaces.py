from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple

class BaseCognitiveTask(ABC):
    """
    Abstract base class for Executive Function evaluation tasks.
    Enforces a strict POMDP (Partially Observable Markov Decision Process) structure.
    """

    @abstractmethod
    def reset(self, difficulty: Dict[str, Any], seed: int, output_dir: str) -> Tuple[str, Dict[str, Any], str, int]:
        """
        Initializes the environment state.
        
        Returns:
            Tuple containing:
            - system_instruction (str): The initial prompt and rules for the LLM.
            - initial_observation (Dict): The first JSON observation of the environment.
            - initial_image_path (str): Path to the generated initial state image.
            - initial_metric (int/float): The starting score/metric (e.g., initial crossings).
        """
        pass

    @abstractmethod
    def step(self, action: Dict[str, Any], step_count: int, output_dir: str) -> Tuple[str, Dict[str, Any], bool, str, int]:
        """
        Executes the agent's action and transitions the environment state.
        
        Returns:
            Tuple containing:
            - feedback_msg (str): Natural language feedback regarding the action's consequence.
            - new_observation (Dict): The updated JSON observation of the environment.
            - is_success (bool): True if the ultimate victory condition is met.
            - image_path (str): Path to the updated state image.
            - current_metric (int/float): The updated score/metric (e.g., current crossings).
        """
        pass

    @abstractmethod
    def get_task_meta(self) -> Dict[str, Any]:
        """
        Returns metadata about the instantiated task for reporting purposes.
        (e.g., total_nodes, difficulty string representation)
        """
        pass