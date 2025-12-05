import json
from pathlib import Path
from typing import List, Dict, Any


def load_json_array(path: str | Path) -> List[str]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError(f"{p} must contain a JSON array of strings.")
    return [str(x).strip() for x in data]

def load_training_data(path: str) -> List[Dict[str, Any]]:
    """
    Loads episodes from a JSON file with structure:
    [
      {"target": "apple", "steps": [["crane","01200"], ["stomp","10010"], ["appel","22222"]]},
      {"target": "spite", "steps": [["soare","01020"], ["stint","21000"], ["spite","22222"]]}
    ]
    Returns a Python list of dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Top-level JSON must be a list of episodes.")
    # Light validation
    for i, ep in enumerate(data):
        if not isinstance(ep, dict) or "steps" not in ep:
            raise ValueError(f"Episode {i} must be an object with a 'steps' field.")
        steps = ep["steps"]
        if not isinstance(steps, list):
            raise ValueError(f"Episode {i} 'steps' must be a list.")
        for j, step in enumerate(steps):
            if not (isinstance(step, (list, tuple)) and len(step) == 2):
                raise ValueError(f"Episode {i} step {j} must be [guess, feedback].")
            guess, fb = step
            if not isinstance(guess, str) or not isinstance(fb, str):
                raise ValueError(f"Episode {i} step {j} guess/feedback must be strings.")
    return data