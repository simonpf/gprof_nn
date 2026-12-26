"""
gprof_nn.download
=================

Functionality to download GPROF-NN retrieval models and auxiliary data.
"""

import logging
from pathlib import Path
from typing import Optional

from filelock import FileLock
from huggingface_hub import hf_hub_download, snapshot_download

from gprof_nn.config import CONFIG


LOGGER = logging.getLogger(__name__)


def download_model(sensor: str) -> Path:
    """
    Download model to gprof_nn model path and return local path.

    Args:
        sensor: The name of the sensor for which to download the model.

    Return:
        The local path of the model.
    """
    model = f"gprof_nn_3d_{sensor.name.lower()}.pt"
    model_path = CONFIG.data.model_path

    if not (model_path / model).exists():
        LOGGER.info("Downloading model file %s to model path %s", model, model_path)
        lock = FileLock((model_path / model).with_suffix(".lock"))
        with lock:
            try:
                hf_hub_download("simonpf/gprof_nn", filename=model, local_dir=model_path)
            except Exception:
                LOGGER.warning(
                    "Didn't find a model for sensor '%s'.",
                    sensor.name
                )
    else:
        LOGGER.debug("Found model at %s.", model_path / model)


    return model_path / model


def download_simulator_model() -> Path:
    """
    Download simulator model to gprof_nn model path and return local path.

    Return:
        The local path of the model.
    """
    model = f"gprof_nn_sim.pt"
    model_path = CONFIG.data.model_path

    if not (model_path / model).exists():
        LOGGER.info("Downloading model file %s to model path %s", model, model_path)
        lock = FileLock((model_path / model).with_suffix(".lock"))
        with lock:
            hf_hub_download("simonpf/gprof_nn", filename=model, local_dir=model_path)
    else:
        LOGGER.debug("Found model at %s.", model_path / model)
    return model_path / model


def update_models() -> Path:
    """
    Update all retrieval models to the latest version.
    """
    from gprof_nn import sensors
    sensor_names = []
    for value in vars(sensors).values():
        if isinstance(value, sensors.Sensor):
            sensor_name = value.sensor_name.split("_")[0]
            sensor_names.append(sensor_name)

    sensor_names = list(set(sensor_names))

    for sensor_name in sensor_names:
        model = f"gprof_nn_3d_{sensor_name.lower()}.pt"
        model_path = CONFIG.data.model_path

        if (model_path / model).exists():
            LOGGER.info("Downloading model file %s to model path %s", model, model_path)
            lock = FileLock((model_path / model).with_suffix(".lock"))
            with lock:
                try:
                    hf_hub_download("simonpf/gprof_nn", filename=model, local_dir=model_path, force_download=True)
                except Exception:
                    LOGGER.warning(
                        "Didn't find a model for sensor '%s'.",
                        sensor_name
                    )


TEST_FILES = {
    "gmi": {
        "l1c": "1C-R.GPM.GMI.XCAL2016-C.20241008-S051110-E064423.060255.V07B.HDF5",
        "preprocessor": "1C-R.GPM.GMI.XCAL2016-C.20241008-S051110-E064423.060255.V07B.pp",
    },
    "amsre": {
        "l1c": "1C.AQUA.AMSRE.XCAL2017-V.20050829-S071027-E084919.017666.V07A.HDF5",
        "preprocessor": "1C.AQUA.AMSRE.XCAL2017-V.20050829-S071027-E084919.017666.V07A.pp",
    },
    "amsr2": {
        "l1c": "1C.GCOMW1.AMSR2.XCAL2016-V.20241008-S064659-E082551.065921.V07A.HDF5",
        "preprocessor": "1C.GCOMW1.AMSR2.XCAL2016-V.20241008-S064659-E082551.065921.V07A.pp",
    },
    "amsr3": {
        "l1c": "1C.GOSATGW.AMSR3.XCAL2026-V.20250816-S044617-E062427.000712.PARV821.nc",
        "preprocessor": "1C.GOSATGW.AMSR3.XCAL2026-V.20250816-S044617-E062427.000712.PARV821.pp",
    },
    "atms": {
        "l1c": "1C.NOAA20.ATMS.XCAL2019-V.20241008-S054520-E072649.035695.V07A.HDF5",
        "preprocessor": "1C.NOAA20.ATMS.XCAL2019-V.20241008-S054520-E072649.035695.V07A.pp",
    },
    "mhs": {
        "l1c": "1C.NOAA19.MHS.XCAL2021-V.20241008-S235823-E014019.080770.V07A.HDF5",
        "preprocessor": "1C.NOAA19.MHS.XCAL2021-V.20241008-S235823-E014019.080770.V07A.pp",
    },
    "ssmis": {
        "l1c": "1C.F18.SSMIS.XCAL2021-V.20241007-S210758-E224949.077231.V07B.HDF5",
        "preprocessor": "1C.F18.SSMIS.XCAL2021-V.20241007-S210758-E224949.077231.V07B.pp",
    },
    "ssmi": {
        "l1c": "1C.F15.SSMI.XCAL2018-V.20050829-S140858-E155042.029522.V07A.HDF5",
        "preprocessor": "1C.F15.SSMI.XCAL2018-V.20050829-S140858-E155042.029522.V07A.pp",
    },
    "tmi": {
        "l1c": "1C.TRMM.TMI.XCAL2021-V.20050829-S013444-E030706.044376.V07A.HDF5",
        "preprocessor": "1C.TRMM.TMI.XCAL2021-V.20050829-S013444-E030706.044376.V07A.pp",
    },
    "tms": {
        "l1c": "1C.TROPICS05.TMS.XCAL2025-N.20250816-S021853-E035109.012694.PARV804.nc",
        "preprocessor": "1C.TROPICS05.TMS.XCAL2025-N.20250816-S021853-E035109.012694.PARV804.pp",
    },
}


def download_test_file(sensor: str, kind: str, dest: Optional[Path] = None) -> Path:
    """
    Download test input file for a given sensor.

    Args:
        sensor: The name of the sensor for which to download the model.
        kind: 'l1c' or 'preprocessor' to download the L1C or preprocessor input file.
        dest: Directory to which to download the file.

    Return:
        The local path of the input file.
    """
    if dest is None:
        dest = Path(".")

    test_file = TEST_FILES.get(sensor, {}).get(kind, None)
    if test_file is None:
        raise ValueError(f"No known test file for sensor '{sensor}' and kind '{kind}'.")
    subfolder = f"test_data/{sensor}"
    lock_file = (dest / test_file).with_suffix(".lock")
    lock = FileLock(lock_file)
    with lock:
        LOGGER.info("Downloading test  file %s to %s", test_file, dest)
        hf_hub_download(
            "simonpf/gprof_nn",
            filename=test_file,
            subfolder=subfolder,
            local_dir=dest,
        )
    if lock_file.exists():
        lock_file.unlink()

    return dest / subfolder / test_file
