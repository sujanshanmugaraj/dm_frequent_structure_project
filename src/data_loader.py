import os
import json
from typing import List, Dict, Any


class ConceptualModelLoader:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_all_models(self) -> List[Dict[str, Any]]:
        models = []

        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        for filename in sorted(os.listdir(self.data_dir)):
            if filename.endswith(".json"):
                file_path = os.path.join(self.data_dir, filename)
                with open(file_path, "r", encoding="utf-8") as f:
                    model = json.load(f)
                    models.append(model)

        return models

    def validate_model(self, model: Dict[str, Any]) -> List[str]:
        errors = []

        required_keys = ["model_id", "classes", "associations", "generalizations"]
        for key in required_keys:
            if key not in model:
                errors.append(f"Missing required key: {key}")

        if errors:
            return errors

        class_ids = set()
        association_ids = set()
        generalization_ids = set()

        # Validate classes
        for cls in model["classes"]:
            if "id" not in cls or "name" not in cls:
                errors.append(f"Invalid class entry in {model.get('model_id', 'unknown')}: {cls}")
                continue

            if cls["id"] in class_ids:
                errors.append(f"Duplicate class ID '{cls['id']}' in model {model['model_id']}")
            class_ids.add(cls["id"])

        # Validate associations
        for assoc in model["associations"]:
            required_assoc_keys = ["id", "name", "source", "target"]
            for key in required_assoc_keys:
                if key not in assoc:
                    errors.append(f"Association missing '{key}' in model {model['model_id']}: {assoc}")

            assoc_id = assoc.get("id")
            if assoc_id in association_ids:
                errors.append(f"Duplicate association ID '{assoc_id}' in model {model['model_id']}")
            association_ids.add(assoc_id)

            source = assoc.get("source")
            target = assoc.get("target")
            if source not in class_ids:
                errors.append(
                    f"Association '{assoc_id}' has invalid source '{source}' in model {model['model_id']}"
                )
            if target not in class_ids:
                errors.append(
                    f"Association '{assoc_id}' has invalid target '{target}' in model {model['model_id']}"
                )

        # Validate generalizations
        for gen in model["generalizations"]:
            required_gen_keys = ["id", "parent", "child"]
            for key in required_gen_keys:
                if key not in gen:
                    errors.append(f"Generalization missing '{key}' in model {model['model_id']}: {gen}")

            gen_id = gen.get("id")
            if gen_id in generalization_ids:
                errors.append(f"Duplicate generalization ID '{gen_id}' in model {model['model_id']}")
            generalization_ids.add(gen_id)

            parent = gen.get("parent")
            child = gen.get("child")
            if parent not in class_ids:
                errors.append(
                    f"Generalization '{gen_id}' has invalid parent '{parent}' in model {model['model_id']}"
                )
            if child not in class_ids:
                errors.append(
                    f"Generalization '{gen_id}' has invalid child '{child}' in model {model['model_id']}"
                )

        return errors

    def validate_all_models(self, models: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        validation_results = {}

        for model in models:
            model_id = model.get("model_id", "unknown_model")
            errors = self.validate_model(model)
            validation_results[model_id] = errors

        return validation_results

    def print_summary(self, models: List[Dict[str, Any]]) -> None:
        print("\nDataset Summary")
        print("-" * 50)
        for model in models:
            print(f"Model ID         : {model['model_id']}")
            print(f"Classes          : {len(model['classes'])}")
            print(f"Associations     : {len(model['associations'])}")
            print(f"Generalizations  : {len(model['generalizations'])}")
            print("-" * 50)