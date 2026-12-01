import subprocess
import sys

DATASETS = ["fer-child", "emotic-child", "heco-child","fused"]
MODELS = [["resnet18", "resnet34", "resnet50"], ["vgg11", "vgg16", "vgg19"], ["mobilenet", "mobilefacenet"], "efficientnet"]
STUDY_NAMES = ["vad_hpo_resnet", "vad_hpo_vgg", "vad_hpo_mobilenet", "vad_hpo"]

def run_command(cmd: list[str]) -> None:
    print(f"\nRunning command:\n{' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Error executing command: {' '.join(cmd)}")
        sys.exit(result.returncode)


def main() -> None:
    for dataset in DATASETS:
        try:
            print(f"\n==================================================")
            print(f" Starting Optuna search for dataset: {dataset}")
            print(f"==================================================")

            for model, study_name in zip(MODELS, STUDY_NAMES):
                if isinstance(model, list):
                    model_key = "--range_model"
                    model_value = ",".join(model)
                elif isinstance(model, str):
                    model_key = "--model"
                    model_value = model
                else:
                    raise ValueError(f"Invalid model type: {type(model)}. Must be str or list.")
            

                optuna_cmd = [
                    sys.executable,
                    "-m",
                    "src.training.optuna_search",
                    model_key,
                    model_value,
                    "--dataset",
                    dataset,
                    "--pretrained",
                    "--freezed",
                    "--criterion",
                    "combined",
                    "--range_ccc_weight",
                    "0.5,0.9,0.1",
                    "--range_batch_size",
                    "8,16,32",
                    "--n_trials",
                    "50",
                    "--data_augmentation",
                    "--ccc_weight",
                    "0.9",
                    "--study_name",
                    study_name,
                ]
                run_command(optuna_cmd)
        except Exception as e:
            print(f"\n==================================================")
            print(f" Error occurred while processing dataset: {dataset}")
            print(f" Error: {e}")
            print(f"==================================================")

    print("\n==================================================")
    print(" Running Log Analysis")
    print("==================================================")
    analysis_cmd = [
        sys.executable,
        "-m",
        "src.evaluation.analyze_optuna_log",
        "--save",
        "--plot",
    ]
    run_command(analysis_cmd)

    print("\nAll experiments and analyses completed successfully!")


if __name__ == "__main__":
    main()