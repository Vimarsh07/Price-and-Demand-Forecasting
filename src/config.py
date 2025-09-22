from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_RAW = BASE_DIR / "data" / "raw" / "sales.csv"
DATA_TARIFFS = BASE_DIR / "data" / "external" / "tariffs.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
ELASTICITY_PATH = BASE_DIR / "models" / "elasticity.json"
RESULTS_PATH = BASE_DIR / "models" / "eval_results.json"
