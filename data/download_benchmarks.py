"""
Downloads the raw benchmark files into the data/ folder.

Run from the project folder:

    python -m data.download_benchmarks
    python -m data.download_benchmarks --benchmarks locomo
    python -m data.download_benchmarks --benchmarks locomo_plus
    python -m data.download_benchmarks --force        (download again, even if the file exists)

Files already downloaded are skipped, so running this twice is safe.
"""

import argparse
import json
import time

import requests
from tqdm import tqdm

import config


# Where each benchmark is downloaded from, and where it is saved.
DOWNLOADS = {
    "longmemeval_s": {
        "url": config.LONGMEMEVAL_S_DOWNLOAD_URL,
        "save_path": config.LONGMEMEVAL_S_RAW_FILE,
    },
    "locomo": {
        "url": config.LOCOMO_DOWNLOAD_URL,
        "save_path": config.LOCOMO_RAW_FILE,
    },
    # Not downloaded by default; ask for it with --benchmarks locomo_plus.
    "locomo_plus": {
        "url": config.LOCOMO_PLUS_DOWNLOAD_URL,
        "save_path": config.LOCOMO_PLUS_RAW_FILE,
    },
}


def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmarks (list of str): which benchmarks to download. Allowed:
              "longmemeval_s", "locomo", "locomo_plus". Default: config.BENCHMARK_NAMES
              (LongMemEval-S and LoCoMo; LoCoMo-Plus only when asked for).
            - force (bool): download again even if the file exists. Default: False.
    """
    parser = argparse.ArgumentParser(description="Download the raw benchmark files into data/.")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=list(DOWNLOADS.keys()),
        default=config.BENCHMARK_NAMES,
        help="Which benchmarks to download (default: longmemeval_s locomo; add locomo_plus to get LoCoMo-Plus).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even if the file already exists.",
    )
    return parser.parse_args()


def format_size(number_of_bytes):
    """Turn a number of bytes into readable text in megabytes.

    Args:
        number_of_bytes (int): A file size in bytes. Must be 0 or more.

    Returns:
        str: The size with one decimal and the unit, for example "264.1 MB".
    """
    size_in_megabytes = number_of_bytes / (1024 * 1024)
    return f"{size_in_megabytes:.1f} MB"


def download_file(url, save_path, label):
    """Download one file from the internet, with a progress bar.

    The file is first saved as "<name>.part" and renamed only when the download
    finishes, so a stopped download never looks like a finished file.

    Args:
        url (str): The web address of the file.
        save_path (pathlib.Path): Where to save the finished file. Its folder must
            exist. An existing file with this name is replaced.
        label (str): A short name shown on the progress bar (for example "locomo").

    Returns:
        None. The file is written to disk.

    Raises:
        requests.HTTPError: If the server answers with an error (for example 404).
        requests.ConnectionError: If there is no internet connection.
        requests.Timeout: If the server does not answer within
            config.DOWNLOAD_TIMEOUT_SECONDS.
    """
    temporary_path = save_path.with_name(save_path.name + ".part")

    response = requests.get(url, stream=True, timeout=config.DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()

    # The server usually tells us the file size, so the bar can show a percentage.
    total_bytes = int(response.headers.get("content-length", 0))

    progress_bar = tqdm(
        total=total_bytes,
        desc=f"Downloading {label}",
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    )

    with open(temporary_path, "wb") as output_file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            output_file.write(chunk)
            progress_bar.update(len(chunk))

    progress_bar.close()

    # The download finished, so give the file its real name.
    temporary_path.replace(save_path)


def check_file_is_valid_json(save_path):
    """Open a downloaded file and count its entries, to make sure it is complete.

    Args:
        save_path (pathlib.Path): Path of a downloaded JSON file.

    Returns:
        int: The number of entries at the top level of the file (for example 500
            for LongMemEval-S, 10 for LoCoMo).

    Raises:
        json.JSONDecodeError: If the file is broken or cut off.
    """
    with open(save_path, "r", encoding="utf-8") as saved_file:
        content = json.load(saved_file)
    return len(content)


def main():
    """Download every chosen benchmark, then print a short summary table.

    Files that already exist are skipped unless --force is given. Every file is
    checked after download (see check_file_is_valid_json).

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed to the terminal.
    """
    arguments = parse_arguments()

    print("=" * 60)
    print(f"Download benchmarks | {', '.join(arguments.benchmarks)} | folder: {config.show_path(config.DATA_FOLDER)}/")
    print("=" * 60)

    config.DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for benchmark_name in arguments.benchmarks:
        url = DOWNLOADS[benchmark_name]["url"]
        save_path = DOWNLOADS[benchmark_name]["save_path"]

        # Skip files that are already here, unless --force is used.
        if save_path.exists() and not arguments.force:
            status = "already here"
        else:
            start_time = time.time()
            download_file(url, save_path, benchmark_name)
            seconds_taken = time.time() - start_time
            status = f"downloaded in {seconds_taken:.0f} s"

        # Check the file opens correctly.
        number_of_entries = check_file_is_valid_json(save_path)
        file_size = format_size(save_path.stat().st_size)
        summary_rows.append((benchmark_name, file_size, number_of_entries, status))

    print()
    print(f"  {'Benchmark':<16} {'Size':>10} {'Entries':>8}   Status")
    print(f"  {'-' * 16} {'-' * 10} {'-' * 8}   {'-' * 20}")
    for benchmark_name, file_size, number_of_entries, status in summary_rows:
        print(f"  {benchmark_name:<16} {file_size:>10} {number_of_entries:>8}   {status}")
    print()
    print("Next step:  python -m data.make_splits")


if __name__ == "__main__":
    main()
