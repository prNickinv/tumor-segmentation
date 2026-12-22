import gzip
import math
import zlib
from typing import BinaryIO

import nibabel as nib
import numpy as np
from nibabel.spatialimages import HeaderDataError
from nibabel.wrapstruct import WrapStructError


class InvalidScan(Exception):
    pass


def read_scan(file: BinaryIO) -> nib.Nifti1Image:
    try:
        with gzip.GzipFile(fileobj=file, mode="rb") as stream:
            image = nib.Nifti1Image.from_file_map(
                {"image": nib.FileHolder(fileobj=stream)}, mmap=False
            )
            if image.ndim != 3 or image.header["magic"] != b"n+1":
                raise InvalidScan("Ожидается трёхмерная КТ NIfTI-1 (.nii.gz)")
            if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
                raise InvalidScan("Укажите размеры вокселя в миллиметрах")

            spacing = np.asarray(image.header.get_zooms())
            if min(image.shape) < 1 or not np.isfinite(spacing).all() or spacing.min() <= 0:
                raise InvalidScan("Некорректные размеры или шаг вокселей КТ")
            if math.prod(image.shape) > 300_000_000:
                raise InvalidScan("Слишком большой объём КТ")

            data = image.get_fdata(dtype=np.float32)
            stream.read(1)  # При достижении конца gzip проверяет контрольную сумму.
            return nib.Nifti1Image(data, image.affine, image.header)
    except (
        OSError,
        EOFError,
        ValueError,
        OverflowError,
        KeyError,
        zlib.error,
        HeaderDataError,
        WrapStructError,
    ) as error:
        raise InvalidScan("Не удалось прочитать файл .nii.gz") from error
