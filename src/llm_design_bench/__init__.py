from llm_design_bench.data import (
    OfflineDataSplit,
    OfflineTensorDataset,
    split_offline_dataset,
)
from llm_design_bench.problem import (
    MethodResult,
    OfflineProblem,
    ProblemMetadata,
    RunContext,
    TaskDescription,
)
from llm_design_bench.registry import make, make_task, register_task, task_names
from llm_design_bench.spaces import BoxSpace, DesignSpace, SimplexSpace
from llm_design_bench.tasks.base import BenchmarkTask, TaskRun, run_task
from llm_design_bench.types import CandidateBatch
from llm_design_bench.transforms import (
    FittedProblemTransforms,
    PreparedOfflineProblem,
    ProblemPreparationConfig,
    TensorStandardizer,
    prepare_offline_problem,
)

__version__ = "0.1.0"

__all__ = [
    "BenchmarkTask",
    "BoxSpace",
    "CandidateBatch",
    "DesignSpace",
    "MethodResult",
    "OfflineDataSplit",
    "OfflineProblem",
    "OfflineTensorDataset",
    "FittedProblemTransforms",
    "PreparedOfflineProblem",
    "ProblemPreparationConfig",
    "ProblemMetadata",
    "RunContext",
    "SimplexSpace",
    "TaskDescription",
    "TensorStandardizer",
    "TaskRun",
    "__version__",
    "make",
    "make_task",
    "prepare_offline_problem",
    "register_task",
    "run_task",
    "split_offline_dataset",
    "task_names",
]


def main() -> None:
    from llm_design_bench.llmdm_cli import main as formal_main

    formal_main()
