"""MLOps orchestration for descriptor workflow model versions."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

REGISTRY_MODEL_NAME = "descriptor_elimination_model"


class ModelRegistry:
    def __init__(self, tracking_uri: Optional[str] = None):
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()

    def register(self, run_id: str, model_name: str = REGISTRY_MODEL_NAME) -> str:
        """Register a run's model artifact in MLflow Model Registry."""
        model_uri = f"runs:/{run_id}/model"
        model_version = mlflow.register_model(model_uri, model_name)
        return str(model_version.version)

    def promote(
        self,
        version: str,
        stage: str = "Production",
        model_name: str = REGISTRY_MODEL_NAME,
    ) -> None:
        """Promote a registered model version to the requested stage."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
            archive_existing_versions=(stage == "Production"),
        )

    def get_production_model(self, model_name: str = REGISTRY_MODEL_NAME):
        return mlflow.sklearn.load_model(f"models:/{model_name}/Production")

    def get_staging_model(self, model_name: str = REGISTRY_MODEL_NAME):
        return mlflow.sklearn.load_model(f"models:/{model_name}/Staging")

    def list_versions(self, model_name: str = REGISTRY_MODEL_NAME) -> list:
        return self.client.search_model_versions(f"name='{model_name}'")

    def compare_and_promote(
        self,
        new_version: str,
        metric: str = "auc_test",
        model_name: str = REGISTRY_MODEL_NAME,
        auto: bool = False,
    ) -> bool:
        """Compare a new version against Production and optionally promote it."""
        prod_versions = [
            version
            for version in self.list_versions(model_name)
            if version.current_stage == "Production"
        ]
        if not prod_versions:
            if auto:
                self.promote(new_version, "Production", model_name)
            return auto

        prod_version = prod_versions[0]
        prod_run = self.client.get_run(prod_version.run_id)
        new_run = self.client.get_run(
            self.client.get_model_version(model_name, new_version).run_id
        )
        prod_score = prod_run.data.metrics.get(metric, 0.0)
        new_score = new_run.data.metrics.get(metric, 0.0)

        if new_score >= prod_score and auto:
            self.promote(new_version, "Production", model_name)
            return True
        return False


class RetriggerEvaluator:
    """Evaluate whether literature or descriptor changes require retraining."""

    def __init__(
        self,
        new_doc_threshold: int = 200,
        descriptor_change_threshold: int = 1,
    ):
        self.new_doc_threshold = new_doc_threshold
        self.descriptor_change_threshold = descriptor_change_threshold

    def should_retrain(
        self,
        new_doc_count: int,
        prev_active_set: List[str],
        curr_active_set: List[str],
        force: bool = False,
    ) -> Tuple[bool, str]:
        if force:
            return True, "강제 재학습 트리거"

        changed = set(prev_active_set) ^ set(curr_active_set)
        if len(changed) >= self.descriptor_change_threshold:
            return True, f"descriptor set 변경 ({len(changed)}개): {sorted(changed)}"

        if new_doc_count >= self.new_doc_threshold:
            return True, f"신규 문헌 {new_doc_count}건 추가"

        return False, "재학습 조건 미충족"


class MLOpsPipeline:
    """VDB/state changes -> retraining -> registry -> promotion gate."""

    def __init__(
        self,
        new_doc_threshold: int = 200,
        descriptor_change_threshold: int = 1,
        tracking_uri: Optional[str] = None,
    ):
        self.registry = ModelRegistry(tracking_uri)
        self.evaluator = RetriggerEvaluator(
            new_doc_threshold,
            descriptor_change_threshold,
        )

    def run_pipeline(
        self,
        train_fn: Callable,
        state,
        new_doc_count: int,
        prev_active_set: List[str],
        auto_promote: bool = False,
        force_retrain: bool = False,
        model_name: str = REGISTRY_MODEL_NAME,
    ) -> Optional[Tuple[str, str]]:
        should, reason = self.evaluator.should_retrain(
            new_doc_count=new_doc_count,
            prev_active_set=prev_active_set,
            curr_active_set=state.active_descriptors(),
            force=force_retrain,
        )
        print(f"재학습 평가: {reason}")
        if not should:
            return None

        run_id = train_fn(state)
        version = self.registry.register(run_id, model_name)
        self.registry.promote(version, stage="Staging", model_name=model_name)
        self.registry.compare_and_promote(
            new_version=version,
            model_name=model_name,
            auto=auto_promote,
        )
        return run_id, version

