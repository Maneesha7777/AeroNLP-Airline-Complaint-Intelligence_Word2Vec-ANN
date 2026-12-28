
import json
import zipfile

original_model = "airline_complaint_model/ann_model.keras"
fixed_model = "airline_complaint_model/fixed_ann_model.keras"

removed_count = 0

unsupported_keys = [
    "quantization_config",
    "input_axes",
    "output_axes",
    "renorm",
    "renorm_clipping",
    "renorm_momentum"
]

def clean_config(obj):
    global removed_count

    if isinstance(obj, dict):
        for key in unsupported_keys:
            if key in obj:
                del obj[key]
                removed_count += 1

        for value in obj.values():
            clean_config(value)

    elif isinstance(obj, list):
        for item in obj:
            clean_config(item)


with zipfile.ZipFile(original_model, "r") as source:
    with zipfile.ZipFile(fixed_model, "w", zipfile.ZIP_DEFLATED) as target:

        for item in source.infolist():
            data = source.read(item.filename)

            if item.filename == "config.json":
                config = json.loads(data.decode("utf-8"))
                clean_config(config)
                data = json.dumps(config).encode("utf-8")

            target.writestr(item, data)

print("Model configuration updated successfully!")
print("Unsupported settings removed:", removed_count)
print("Original model preserved:", original_model)
print("Fixed model:", fixed_model)
