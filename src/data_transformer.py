import os
import json
import argparse
from typing import Dict, List, Any

def parse_eamodelset(base_dir: str, max_models: int = None) -> List[Dict[str, Any]]:
    """Parse EAModelSet specific JSON format."""
    models = []
    if not os.path.exists(base_dir):
        print(f"Warning: EAModelSet directory not found: {base_dir}")
        return models

    count = 0
    for subdir in os.listdir(base_dir):
        subdir_path = os.path.join(base_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        
        model_file = os.path.join(subdir_path, "model.json")
        if not os.path.exists(model_file):
            continue
            
        with open(model_file, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"Error parsing {model_file}: {e}")
                continue
                
        elements = data.get("elements", [])
        relationships = data.get("relationships", [])
        
        classes_map = {}
        for el in elements:
            classes_map[str(el["id"])] = {"id": str(el["id"]), "name": el.get("name", "Unnamed")}
        
        associations_map = {}
        generalizations_map = {}
        
        # Archimate Specialization maps to Generalization where source=Specific/Child, target=General/Parent
        for rel in relationships:
            rel_type = rel.get("type", "")
            source = str(rel.get("sourceId", ""))
            target = str(rel.get("targetId", ""))
            
            if not source or not target:
                continue
                
            rel_id = str(rel.get("id", f"rel_{len(associations_map) + len(generalizations_map)}"))
            
            if rel_type == "Specialization":
                generalizations_map[rel_id] = {
                    "id": rel_id,
                    "child": source,
                    "parent": target
                }
            else:
                associations_map[rel_id] = {
                    "id": rel_id,
                    "name": rel.get("name", rel_type),
                    "source": source,
                    "target": target
                }
                
        models.append({
            "model_id": f"ea_{subdir}",
            "classes": list(classes_map.values()),
            "associations": list(associations_map.values()),
            "generalizations": list(generalizations_map.values())
        })
        
        count += 1
        if max_models and count >= max_models:
            break
            
    print(f"Parsed {count} models from EAModelSet")
    return models


def parse_ontouml(base_dir: str, max_models: int = None) -> List[Dict[str, Any]]:
    """Parse OntoUML JSON format via tree traversal."""
    models = []
    if not os.path.exists(base_dir):
        print(f"Warning: OntoUML directory not found: {base_dir}")
        return models

    count = 0
    for subdir in os.listdir(base_dir):
        subdir_path = os.path.join(base_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue
        
        model_file = os.path.join(subdir_path, "ontology.json")
        if not os.path.exists(model_file):
            continue
            
        with open(model_file, "r", encoding="utf-8", errors="replace") as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"Error parsing {model_file}: {e}")
                continue

        classes_map = {}
        relations_map = {}
        generalizations_map = {}
        
        def traverse(obj):
            if isinstance(obj, dict):
                obj_type = obj.get("type")
                if obj_type == "Class":
                    classes_map[obj["id"]] = {"id": str(obj["id"]), "name": obj.get("name", "Unnamed")}
                elif obj_type == "Relation":
                    props = obj.get("properties", [])
                    if props and len(props) >= 2 and isinstance(props[0], dict) and isinstance(props[1], dict):
                        source_prop_type = props[0].get("propertyType") or {}
                        target_prop_type = props[1].get("propertyType") or {}
                        source_prop = str(source_prop_type.get("id", ""))
                        target_prop = str(target_prop_type.get("id", ""))
                        relations_map[obj["id"]] = {
                            "id": str(obj["id"]),
                            "name": obj.get("name", obj_type),
                            "source": source_prop,
                            "target": target_prop
                        }
                elif obj_type == "Generalization":
                    parent = str(obj.get("general", {}).get("id", ""))
                    child = str(obj.get("specific", {}).get("id", ""))
                    generalizations_map[obj["id"]] = {
                        "id": str(obj["id"]),
                        "parent": parent,
                        "child": child
                    }
                
                for key, val in obj.items():
                    if key not in ["diagrams", "propertyAssignments"]:
                        traverse(val)
            elif isinstance(obj, list):
                for item in obj:
                    traverse(item)

        traverse(data)
        
        valid_associations = [r for r in relations_map.values() if r["source"] and r["target"] and r["source"] in classes_map and r["target"] in classes_map]
        valid_generalizations = [g for g in generalizations_map.values() if g["parent"] and g["child"] and g["parent"] in classes_map and g["child"] in classes_map]

        if not classes_map:
            continue

        models.append({
            "model_id": f"onto_{subdir}",
            "classes": list(classes_map.values()),
            "associations": valid_associations,
            "generalizations": valid_generalizations
        })

        count += 1
        if max_models and count >= max_models:
            break

    print(f"Parsed {count} models from OntoUML")
    return models


def validate_schema(model: Dict[str, Any]) -> bool:
    """Basic validation of the parsed schema."""
    if not isinstance(model.get('classes'), list): return False
    
    class_ids = {c['id'] for c in model['classes']}
    
    for assoc in model.get('associations', []):
        if assoc['source'] not in class_ids or assoc['target'] not in class_ids:
            return False
            
    for gen in model.get('generalizations', []):
        if gen['parent'] not in class_ids or gen['child'] not in class_ids:
            return False
            
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transform OntoUML and EAModelSet to unified JSON.")
    parser.add_argument("--max-models", type=int, default=None, help="Maximum number of models to process per repository")
    parser.add_argument("--output-dir", type=str, default="data/scaled_dataset", help="Output directory for JSON files")
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ea_dir = os.path.join(project_root, "eamodelset_tmp", "dataset", "processed-models")
    onto_dir = os.path.join(project_root, "ontouml_models_tmp", "models")
    
    output_dir = os.path.join(project_root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("Starting dataset transformation...")
    ea_models = parse_eamodelset(ea_dir, args.max_models)
    onto_models = parse_ontouml(onto_dir, args.max_models)
    
    all_models = ea_models + onto_models
    valid_count = 0
    
    for item in all_models:
        if validate_schema(item):
            out_file = os.path.join(output_dir, f"{item['model_id']}.json")
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(item, f, indent=2)
            valid_count += 1
        else:
            print(f"Skipping invalid model: {item['model_id']}")

    print(f"Transformation complete. Exported {valid_count} valid models to {output_dir}")
