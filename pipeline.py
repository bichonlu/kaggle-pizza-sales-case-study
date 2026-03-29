"""Run the full analysis pipeline: data → eda → model."""

from pizza_analysis.data import run_data
from pizza_analysis.eda import run_eda
from pizza_analysis.model import run_models

if __name__ == "__main__":
    run_data()
    run_eda()
    run_models()
    print("\nPipeline complete. Report at reports/analysis.md")
