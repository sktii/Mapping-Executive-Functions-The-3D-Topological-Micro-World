import os
import json
import time
import datetime
from collections import deque
from typing import Callable
from IPython.display import display, Image

# Import the abstract interface
from src.core.interfaces import BaseCognitiveTask

def run_evaluation(
    agent_func: Callable, 
    task: BaseCognitiveTask, 
    difficulty: dict, 
    model_name: str = "Unknown_Model", 
    seed: int = 42, 
    output_base_dir: str = "./results", 
    max_steps: int = 20,
    max_observation_window: int = 6  # 👈 Hybrid Memory limit set to 6
):
    """
    Generic execution loop with Hybrid Memory Architecture to prevent context window saturation.
    """
    # 1. Format safe folder name and setup directories
    safe_model_name = model_name.replace("/", "-").replace("@", "-").replace(":", "-")
    task_meta = task.get_task_meta()
    diff_str = task_meta.get("difficulty_str", "UnknownDiff")
    
    folder_name = f"{safe_model_name}_{diff_str}_Seed{seed}"
    out_dir = os.path.join(output_base_dir, folder_name)
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"[System] Initializing evaluation pipeline... (Artifacts routed to {out_dir}/)")
    
    # 2. Reset the cognitive task environment
    sys_instruction, initial_obs_data, init_img_path, current_metric = task.reset(difficulty, seed, out_dir)
    
    # Initialize Hybrid Memory Structures
    action_history = []
    observation_window = deque(maxlen=max_observation_window)
    
    # State Initialization
    step = 1
    exception_count = 0
    is_success = False   
    md_body = ""  
    start_time = time.time()
    total_api_time = 0.0
    current_obs_data = initial_obs_data

    # Initialize the structured JSON Log dictionary
    json_log = {
        "metadata": {
            "task_name": task_meta.get("Task_Name", "Unknown_Task"),
            "target_faculty": task_meta.get("Target_Faculty", "Unknown_Faculty"),
            "model_name": model_name,
            "seed": seed,
            "difficulty": difficulty,
            "start_time": datetime.datetime.now().isoformat()
        },
        "trajectory": []
    }

    md_body += f"## Step 0 (Initial State)\n- **Primary Metric:** {current_metric}\n![Step 0](step_0.png)\n\n"
    print(f"================ Step 0 (Initial) ================\n[Observation] Current Metric: {current_metric}")
    if os.path.exists(init_img_path):
        display(Image(filename=init_img_path)) 

    # 3. Main POMDP Execution Loop
    while step <= max_steps:
        print(f"================ Step {step} ================")
        print(f"[Observation] Current Metric: {current_metric}")
        
        # Update Short-term Observation Window (Slides automatically due to deque maxlen)
        observation_window.append(f"Step {step} Observation:\n{json.dumps(current_obs_data)}")
        
        # Dynamic Prompt Assembly
        dynamic_prompt = sys_instruction + "\n\n"
        
        if action_history:
            dynamic_prompt += "=== [Long-term Action History] ===\n"
            dynamic_prompt += "\n".join(action_history) + "\n\n"
            
        dynamic_prompt += f"=== [Recent Observations (Max {max_observation_window})] ===\n"
        for obs_str in observation_window:
            dynamic_prompt += obs_str + "\n\n"
            
        dynamic_prompt += f"=== [Current Request: Step {step}] ===\n"
        dynamic_prompt += "Based on the history and the latest observation, what is your next action?"
        
        print("[System] Agent inference in progress...")
        
        step_log = {
            "step": step,
            "observation": current_obs_data,
            "raw_llm_response": None,
            "agent_thought": None,
            "agent_action": None,
            "environment_feedback": None,
            "metric_after_action": None,
            "api_latency_sec": 0.0,
            "exception_raised": None
        }
        
        try:
            start_api = time.perf_counter()
            response_text = agent_func(dynamic_prompt)  # Pass the assembled prompt instead of += history
            api_duration = time.perf_counter() - start_api
            total_api_time += api_duration
            
            step_log["api_latency_sec"] = round(api_duration, 4)
            step_log["raw_llm_response"] = response_text

            # --- Robust JSON Extraction ---
            clean_text = response_text.strip()
            
            start_idx = clean_text.find('{')
            end_idx = clean_text.rfind('}')
            
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_str = clean_text[start_idx:end_idx+1]
                try:
                    ai_decision = json.loads(json_str)
                except json.JSONDecodeError as e:
                    raise ValueError(f"JSON decode error: {e}. Extracted string was: {json_str}")
            else:
                raise ValueError("No valid JSON object bounds '{' and '}' found in the response.")
            # ------------------------------

            thought = ai_decision.get('thought_process', 'No thought provided')
            kwargs = ai_decision.get('kwargs', {})
            tool_name = ai_decision.get('tool_name', 'unknown_tool')
            
            step_log["agent_thought"] = thought
            step_log["agent_action"] = {"tool_name": tool_name, "kwargs": kwargs}
            
            print(f"[Agent Thought]: {thought}\n[Action Invoked]: {tool_name} | Params: {kwargs}")
            
            # Execute Action
            feedback_msg, new_obs_data, success_flag, img_path, new_metric = task.step(ai_decision, step, out_dir)
            
            if os.path.exists(img_path):
                display(Image(filename=img_path))
            
            step_log["environment_feedback"] = feedback_msg
            step_log["metric_after_action"] = new_metric
            
            # Update Long-term Action History
            action_summary = f"Step {step}: Action({tool_name}, {kwargs}) -> Feedback: {feedback_msg} | Metric: {new_metric}"
            action_history.append(action_summary)
            
            md_body += f"## Step {step}\n**🧠 AI Thought:** {thought}\n\n**🛠️ Action:** `{tool_name}`, Params: `{kwargs}`\n\n![Step {step}](step_{step}.png)\n\n"
            md_body += f"**⚖️ Environment Feedback:** {feedback_msg} (Current Metric: {new_metric})\n\n---\n"
            
            current_metric = new_metric
            current_obs_data = new_obs_data
            json_log["trajectory"].append(step_log)
            
            if success_flag:
                is_success = True  
                md_body += f"## 🎉 SUCCESS!\nAgent successfully resolved the task constraints at Step {step}.\n"
                print(f"🏆 [SUCCESS] Victory condition confirmed by the task engine!")
                break
                
            consecutive_errors = 0
            step += 1
            
        except Exception as e:
            exception_count += 1
            consecutive_errors = locals().get('consecutive_errors', 0) + 1
            error_msg = str(e)
            step_log["exception_raised"] = error_msg
            json_log["trajectory"].append(step_log)
            
            print(f"[Error] Action execution failed: {error_msg}")
            print(f"[Warning] Agent failed strict formatting compliance (Total Exceptions: {exception_count})")
            
            # Document the failed action in history to prevent endless repetition of bad formats
            action_history.append(f"Step {step}: ERROR -> Formatting or Execution Failed ({error_msg})")
            
            if consecutive_errors >= 10:
                print("[FATAL] Exceeded maximum consecutive format violations. Terminating evaluation.")
                md_body += f"\n\n**💀 FATAL ERROR:** Agent continuously failed structural compliance. Evaluation aborted at Step {step}.\n"
                break 

            md_body += f"**❌ Exception Encountered:** {error_msg} (Retrying Step {step}...)\n\n---\n"
            
        time.sleep(1)

    # 4. Final Data Compilation
    duration = time.time() - start_time
    minutes, seconds = divmod(duration, 60)
    
    json_log["metadata"]["final_status"] = "Success" if is_success else "Failed"
    actual_steps = step if is_success else step - 1
    json_log["metadata"]["total_steps"] = actual_steps
    json_log["metadata"]["total_api_time_sec"] = round(total_api_time, 2)
    json_log["metadata"]["total_exceptions"] = exception_count
    json_log["metadata"]["end_time"] = datetime.datetime.now().isoformat()

    json_path = os.path.join(out_dir, "trajectory_log.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_log, f, indent=4, ensure_ascii=False)
    print(f"[System] Structured POMDP trajectory saved: {json_path}")

    md_header = f"# Mapping Executive Functions: The 3D Topological Micro-World\n"
    md_header += f"## Benchmark: Tangled\n"
    md_header += f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    md_header += f"**Model:** {model_name}\n"
    md_header += f"**Difficulty Settings:** {difficulty}\n"
    
    for key, val in task_meta.items():
        if key != "difficulty_str":
            md_header += f"**{key}:** {val}\n"
    md_header += f"**Cost Step:** {actual_steps}\n"
    md_header += f"**Cost Time:** {total_api_time:.2f}s\n"
    md_header += f"**Exception Behavior:** {exception_count}\n"
    md_header += f"**Final Result:** {'Success 🎉' if is_success else 'Failed 💀'}\n\n---\n\n" 

    final_md_content = md_header + md_body

    print(f"\n[System] Evaluation Terminated. Total Time: {int(minutes)}m {seconds:.2f}s | Format Exceptions: {exception_count}")
    
    report_path = os.path.join(out_dir, "Agent_Report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(final_md_content)
    print(f"[System] Executive report successfully compiled: {report_path}")

    ### benchmark return
    # Calculate Execution Agility
    # Formula: 1 / (cost_step * cost_time)
    # If the task failed or API time is 0, agility is exactly 0.0.
    if is_success and actual_steps > 0 and total_api_time > 0:
        execution_agility = 1.0 / (actual_steps * total_api_time)
    else:
        execution_agility = 0.0

    print(f"[System] Calculated Execution Agility: {execution_agility:.5f}")

    # Return the comprehensive metrics dictionary
    return {
        "execution_agility": execution_agility,
        "cost_step": actual_steps,
        "cost_time": total_api_time,
        "exception_count": exception_count,
        "is_success": is_success
    }