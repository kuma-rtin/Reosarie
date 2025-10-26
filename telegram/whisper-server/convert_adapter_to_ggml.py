"""
Script to download a Whisper PEFT adapter and save as a merged model.
This merged model is then converted to ggml format using the conversion utility from whisper.cpp.

The script performs several downloads if the required files are not already present:
- The specified base Whisper model from Hugging Face (will be merged with the PEFT adapter)
- The WhisperProcessor for the specified base model from HuggingFace
- The PEFT adapter weights
- The conversion utility script from whisper.cpp
- The OpenAI Whisper repository (needed for conversion)

Requires:
- transformers (tested with version 4.57.1)
- peft (tested with version 0.17.1)
- torch (tested with version 2.2.2)
- numpy (tested with version 1.26.4)
- scipy (tested with version 1.16.2)
- bitsandbytes (if using 8-bit models, tested with version 0.42.0)
- requests (tested with version 2.32.5)
- git installed on the system for cloning the repository (will be called via subprocess)

The required packages can be installed via uv with `uv sync` from the model-server directory (will use the uv.lock file to install the correct versions).
Git can be installed via your system's package manager or from source.

Usage:
    python convert_adapter_to_ggml.py \
        --model-name openai/whisper-base \
        --adapter-name kuma-rtin/whisper_swissdial-spc \
        --save-dir ./models/whisper_base_swissdial-spc \
        --model-output-name whisper_swissdial-spc \
        --conversion-utils-dir ./model_conversion_utils/ \
        --cleanup
"""

import argparse
from pathlib import Path
import shutil
import subprocess

import requests
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "openai/whisper-base"
ADAPTER_NAME = "kuma-rtin/whisper_swissdial-spc"
SAVE_DIR = BASE_DIR / "models/whisper_base_swissdial-spc"
MODEL_OUTPUT_NAME = "whisper_swissdial-spc"
CONVERSION_UTILS_DIR = BASE_DIR / "model_conversion_utils/"

# Path to the conversion script from whisper.cpp
CONVERSION_SCRIPT_URL = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/refs/heads/master/models/convert-h5-to-ggml.py"

# Path to the OpenAI Whisper repository (needed for conversion)
ORIGINAL_WHISPER_REPO_URL = "https://github.com/openai/whisper"


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert a Whisper PEFT adapter to a merged model that can be used for conversion to ggml."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_NAME,
        help="Base Whisper model name or path. Must contain the original model name (i.e., 'base', 'small', etc.) to download dims info.",
    )
    parser.add_argument(
        "--adapter-name",
        type=str,
        default=ADAPTER_NAME,
        help="PEFT adapter name or path.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=SAVE_DIR,
        help="Directory to save the merged model and the ggml model.",
    )
    parser.add_argument(
        "--model-output-name",
        type=str,
        default=MODEL_OUTPUT_NAME,
        help="Name to save the merged HuggingFace model as. Will also be used for the final ggml model file name.",
    )
    parser.add_argument(
        "--conversion-utils-dir",
        type=str,
        default=CONVERSION_UTILS_DIR,
        help="Directory to save the conversion utility scripts.",
    )
    parser.add_argument(
        "--cleanup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, temporary files and directories created during the process will be deleted after conversion. Only the final ggml model will be kept.",
    )
    return parser.parse_args()


def download_file(url: str, output_file: Path) -> None:
    """Downloads a file from a URL to a specified output path using the requests library."""
    try:
        # Use a stream to handle large files efficiently
        with requests.get(url, stream=True) as r:
            r.raise_for_status()  # Raise an HTTPError for bad responses (4xx or 5xx)

            # Ensure the output directory exists
            output_file.parent.mkdir(parents=True, exist_ok=True)

            # Write the content to the file in chunks
            with open(output_file, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            print(f"Download completed successfully. Saved to: `{output_file}`")

    except requests.exceptions.RequestException as e:
        print(f"An error occurred during the request: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def clone_repo_subprocess(repo_url: str, local_path: Path) -> None:
    """
    Clones a Git repository using the subprocess module to call the 'git clone' command.
    """
    try:
        # Create the local directory if it doesn't exist
        if not local_path.exists():
            local_path.mkdir(parents=True, exist_ok=True)

        print(f"Cloning {repo_url} into {local_path}...")

        # We use check=True to raise an exception if the command fails
        subprocess.run(
            ["git", "clone", repo_url, local_path],
            check=True,
            capture_output=True,
            text=True,
        )

        print("Repository cloned successfully!")

    except subprocess.CalledProcessError as e:
        print(f"Error cloning repository: {e.stderr}")
    except FileNotFoundError:
        print(
            "Error: The 'git' command was not found. Please ensure Git is installed and in your PATH."
        )
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


def load_and_save_peft_for_conversion(args) -> Path:
    """
    Load a Whisper PEFT model and save the merged model with parameters for conversion.

    Args:
        args: Command-line arguments containing model and adapter names, save directory,
            and output file name

    Returns:
        Path to the saved merged model file.
    """

    model_name = args.model_name
    adapter_name = args.adapter_name
    save_dir = Path(args.save_dir)
    save_path = save_dir / args.model_output_name

    if save_path.exists():
        print(
            f"Merged model dir already exists at `{save_path}`. Please delete this folder if you want to re-download. Skipping merge and save for now."
        )
        return save_path

    print(f"Loading base model `{model_name}` and adapter `{adapter_name}`...")
    base_model = WhisperForConditionalGeneration.from_pretrained(model_name)
    base_processor = WhisperProcessor.from_pretrained(model_name)
    peft_model = PeftModel.from_pretrained(base_model, adapter_name)
    merged_model = peft_model.merge_and_unload()

    # Ensure save directory exists
    if not save_dir.exists():
        save_dir.mkdir(parents=True, exist_ok=True)

    # Save merged Hugging Face model
    merged_model.save_pretrained(save_path)
    base_processor.save_pretrained(save_path)

    return save_path


def convert_peft_to_ggml(args, saved_model_path: Path) -> Path:
    """
    Convert the merged PEFT model to ggml format using the conversion utility.

    Args:
        args: Command-line arguments containing save directory and output file name

    Returns:
        Path to the converted ggml model file.
    """
    ggml_output_path = saved_model_path.with_suffix(".ggml")
    if ggml_output_path.exists():
        print(
            f"ggml model file already exists at `{ggml_output_path}`. Skipping conversion."
        )
        return ggml_output_path

    conversion_utils_dir = Path(args.conversion_utils_dir)

    # If the conversion utility script is not present, download it
    conversion_script_path = conversion_utils_dir / Path(CONVERSION_SCRIPT_URL).name
    if not conversion_script_path.exists():
        print(f"Downloading conversion script to `{conversion_script_path}`...")
        download_file(CONVERSION_SCRIPT_URL, conversion_script_path)
    else:
        print(
            f"Conversion script already exists at `{conversion_script_path}`. Skipping download."
        )

    # Download OpenAI's Whisper repository as it is required for the conversion script
    whisper_repo_dir = conversion_utils_dir / "whisper_repo"
    if not whisper_repo_dir.exists():
        print(
            f"Whisper repository not found. Cloning OpenAI's Whisper repository to `{whisper_repo_dir}`..."
        )
        clone_repo_subprocess(ORIGINAL_WHISPER_REPO_URL, whisper_repo_dir)
    else:
        print(
            f"Whisper repository already exists at `{whisper_repo_dir}`. Skipping clone."
        )

    # Run the conversion script
    print(f"Converting merged model to ggml format at `{ggml_output_path}`...")
    subprocess.run(
        [
            "python",
            str(conversion_script_path),
            str(saved_model_path),
            str(whisper_repo_dir),
            str(ggml_output_path.parent),
        ],
        check=True,
    )

    # Rename the output file to match desired naming
    saved_ggml_path = ggml_output_path.parent / "ggml-model.bin"
    saved_ggml_path.rename(ggml_output_path)

    return ggml_output_path


def cleanup_temporary_files(
    args, saved_model_path: Path, conversion_utils_dir: Path
) -> None:
    """
    Remove temporary files and directories created during the conversion process.
    Only keeps the final ggml model file.

    Args:
        args: Command-line arguments
        saved_model_path: Path to the merged HuggingFace model directory
        conversion_utils_dir: Path to the conversion utilities directory
    """
    print("\nCleaning up temporary files...")

    # Remove the merged HuggingFace model directory
    if saved_model_path.exists():
        print(f"  Removing merged model directory: `{saved_model_path}`")
        shutil.rmtree(saved_model_path)

    # Remove the conversion utilities directory (conversion script + whisper repo)
    if conversion_utils_dir.exists():
        print(f"  Removing conversion utilities directory: `{conversion_utils_dir}`")
        shutil.rmtree(conversion_utils_dir)

    print("Cleanup completed!")


def main():
    """Main function to convert and save the PEFT model."""
    args = parse_args()

    # Load and save the PEFT model with merged weights
    saved_model_path = load_and_save_peft_for_conversion(args)
    print(f"Merged model with adapter saved to: `{saved_model_path}`")

    # Convert the saved merged model to ggml format
    # Also loads utility scripts if not already present
    ggml_output_path = convert_peft_to_ggml(args, saved_model_path)

    print(f"Conversion to ggml format completed: `{ggml_output_path}`")
    print(
        f"You can now use the converted ggml model with the merged adapter ({args.adapter_name}) with whisper.cpp or any other compatible tool."
    )

    # Clean up temporary files if requested
    if args.cleanup:
        conversion_utils_dir = Path(args.conversion_utils_dir)
        cleanup_temporary_files(args, saved_model_path, conversion_utils_dir)
        print(f"\nFinal ggml model available at: `{ggml_output_path}`")


if __name__ == "__main__":
    main()
