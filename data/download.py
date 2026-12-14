"""
Downloads one file from the internet into data/, with a progress bar.

Used by data/dmr/dmr.py and data/longmemeval/longmemeval.py. You do not run
this file by itself.

The file is first saved as "<name>.part" and renamed only when the download
finishes, so a stopped download never looks like a finished file.
"""

import requests
from tqdm import tqdm

import config


def download_file(url, save_path, label):
    """Download one file, showing a progress bar.

    Args:
        url (str): The web address of the file.
        save_path (pathlib.Path): Where to save the finished file. Its folder is
            made if needed. An existing file with this name is replaced.
        label (str): A short name shown on the progress bar (for example "dmr").

    Returns:
        None. The file is written to disk.

    Raises:
        requests.HTTPError: If the server answers with an error (for example 404).
        requests.ConnectionError: If there is no internet connection.
        requests.Timeout: If the server does not answer within config.DOWNLOAD_TIMEOUT_SECONDS.

    Example:
        download_file(config.DMR_DOWNLOAD_URL, config.DMR_RAW_FILE, "dmr")
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = save_path.with_name(save_path.name + ".part")

    response = requests.get(url, stream=True, timeout=config.DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()

    # The server usually tells us the file size, so the bar can show a percentage.
    total_bytes = int(response.headers.get("content-length", 0))
    progress_bar = tqdm(total=total_bytes, desc=f"Downloading {label}", unit="B", unit_scale=True, unit_divisor=1024)

    with open(temporary_path, "wb") as output_file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            output_file.write(chunk)
            progress_bar.update(len(chunk))
    progress_bar.close()

    # The download finished, so give the file its real name.
    temporary_path.replace(save_path)
