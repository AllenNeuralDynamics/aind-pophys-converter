"""This module provides functionality to stitch together multiple TIFF files"""

import argparse
import json
import logging
import os
import re
from collections import defaultdict
from datetime import datetime as dt
from pathlib import Path
from typing import List, Tuple

import h5py as h5
import numpy as np
from aind_pophys_metadata import find_one
from pydantic import BaseModel, Field
from ScanImageTiffReader import ScanImageTiffReader

from aind_pophys_converter.utils.metadata_utils import (
    ConverterMetadata,
    load_converter_metadata,
)

#: Frames read from a tiff file at a time; a 4660 x 512 int16 frame is
#: about 4.8 MB, so a chunk stays under 0.5 GB.
_CHUNK_FRAMES = 100


class BergamoSettings(BaseModel):
    """Settings required to stitch Bergamo images"""

    input_dir: Path = Field(description="directory of tiff files")
    output_dir: Path = Field(description="where to save the hdf5 file")
    debug: bool = Field(
        default=False,
        description=(
            "If True, process only the first tiff file per epoch "
            "instead of the full dataset."
        ),
    )


class BaseStitcher:
    """Base class for stitching TIFF files into a single HDF5 file"""

    def __init__(
        self,
        bergamo_settings: BergamoSettings,
        metadata: ConverterMetadata,
    ) -> None:
        """Initialize the stitcher with settings and converter metadata.

        Parameters
        ----------
        bergamo_settings : BergamoSettings
            CLI-driven settings (input/output dirs, debug flag).
        metadata : ConverterMetadata
            Schema-agnostic metadata loaded from v1 or v2 input.
        """
        self.input_dir = bergamo_settings.input_dir
        self.output_dir = bergamo_settings.output_dir
        self.debug = bergamo_settings.debug
        self.metadata = metadata

    def write_images(
        self,
        image_data_to_cache: List[np.ndarray],
        initial_frame: int,
        cache_filepath: Path,
    ) -> None:
        """
        Cache images to disk

        Parameters
        ----------
        image_data_to_cache : List[np.ndarray]
            A list of image data to cache
        initial_frame : int
            The index of the first frame to concatenate to the array
        cache_filepath : Path
            The filepath to the cache file (should be a temporary file)

        Returns
        -------
        """
        with h5.File(cache_filepath, "a") as f:
            f["data"].resize(initial_frame + len(image_data_to_cache), axis=0)
            f["data"][
                initial_frame : initial_frame + len(image_data_to_cache)
            ] = image_data_to_cache

    def write_final_output(
        self,
        output_filepath: Path,
        **kwargs: dict,
    ) -> None:
        """Writes the final output to disk along with the metadata.
        Clears the temporary
        hdf5 data file

        Parameters
        ----------
        output_filepath : Path
            The filepath to the output file
        **kwargs : dict
            The metadata to write to disk

        Returns
        -------
        None
        """

        # b/c this seems to take a long time
        logging.info("Writing final output file")
        start_time = dt.now()
        with h5.File(output_filepath, "a") as f:
            for key, value in kwargs.items():
                meta_size = 1
                f.create_dataset(
                    key,
                    (meta_size),
                    maxshape=(meta_size,),
                    dtype=h5.special_dtype(vlen=str),
                )
                f[key].resize(meta_size, axis=0)
                f[key][:] = value
        total_time = (dt.now() - start_time).seconds
        logging.info(f"{total_time} seconds to write data")
        logging.info("Finished...")


class BergamoTiffStitcher(BaseStitcher):
    """Class to stitch together TIFF files from a Bergamo session"""

    def __init__(
        self,
        bergamo_settings: BergamoSettings,
        metadata: ConverterMetadata,
    ) -> None:
        """Initialize the BergamoTiffStitcher with settings and metadata."""
        super().__init__(bergamo_settings, metadata=metadata)

    def _discover_tiff_epochs(self) -> dict:
        """Resolve stimulus epochs to their tiff files, in acquisition order.

        Iterates the stimulus epochs recorded in the acquisition metadata,
        ordered by start time (``metadata.epoch_stems``), and resolves each
        to the ``*.tif`` files on disk whose filename stem (everything before
        the trailing ``_NNNNN`` numeric suffix) matches, sorted by numeric
        suffix. Files on disk whose stem no epoch names -- including the
        ``stack`` z-stack calibration scans -- are ignored.

        Returns
        -------
        dict
            ``{stem: {"tiff_files": [sorted absolute path strings]}}``,
            insertion-ordered by acquisition start time.

        Raises
        ------
        ValueError
            If the acquisition metadata records no stimulus epochs, or if an
            epoch's tiff files are missing from input_dir.
        """
        if not self.metadata.epoch_stems:
            raise ValueError(
                "No stimulus epochs found in the acquisition metadata for "
                f"{self.input_dir}; cannot stitch Bergamo epochs."
            )

        _suffix = re.compile(r"^(.+)_(\d+)$")
        groups: dict = defaultdict(list)

        for tif in self.input_dir.glob("*.tif"):
            m = _suffix.match(tif.stem)
            stem = m.group(1) if m else tif.stem
            groups[stem].append(tif)

        def _sort_key(p: Path) -> int:
            """Extract numeric suffix for sorting."""
            m = _suffix.match(p.stem)
            return int(m.group(2)) if m else 0

        epochs = {}
        for stem in self.metadata.epoch_stems:
            if stem not in groups:
                raise ValueError(
                    f"Stimulus epoch '{stem}' from the acquisition metadata "
                    f"has no tiff files in {self.input_dir}."
                )
            epochs[stem] = {
                "tiff_files": [
                    str(p) for p in sorted(groups[stem], key=_sort_key)
                ]
            }
        if self.debug:
            logging.info(
                "Debug mode: limiting to 1 file per epoch "
                "(was %s files total).",
                sum(len(v["tiff_files"]) for v in epochs.values()),
            )
            epochs = {
                stem: {"tiff_files": v["tiff_files"][:1]}
                for stem, v in epochs.items()
            }
        return epochs

    def _get_image_dim(self) -> Tuple[int, ...]:
        """Grab image shape from metdata"""
        file_path = find_one(self.input_dir, "*.tif", recursive=False)
        with ScanImageTiffReader(str(file_path)) as reader:
            return reader.shape()[1:]

    def write_planes(
        self,
        epochs: dict,
        outputs: List[Tuple[Path, slice]],
        frame_shape: Tuple[int, int],
    ) -> Tuple[int, ...]:
        """Write each plane of every tiff file to its own HDF5 file.

        Reads each file once, ``_CHUNK_FRAMES`` frames at a time, and writes
        each output's rows of every chunk. Every output records the same
        epoch, trial, file and header metadata.

        Parameters
        ----------
        epochs : dict
            Epochs from :meth:`_discover_tiff_epochs`.
        outputs : list of (Path, slice)
            Output HDF5 path and the rows of each frame it holds.
        frame_shape : tuple of (int, int)
            ``(rows, columns)`` every tiff frame must have.

        Returns
        -------
        tuple of int
            Shape of the last file read, ``(frames, rows, columns)``.

        Raises
        ------
        ValueError
            If a file's frames are not ``frame_shape``, or no tiff file was
            processed.
        """
        start_time = dt.now()
        for path, rows in outputs:
            plane_shape = (len(range(frame_shape[0])[rows]), frame_shape[1])
            with h5.File(path, "w") as f:
                f.create_dataset(
                    "data",
                    (0, *plane_shape),
                    chunks=True,
                    maxshape=(None, *plane_shape),
                    dtype="int16",
                )
        epoch_location = {}
        trial_locations = {}
        header_data = {}
        frame_count = 0
        image_shape = None
        for epoch in epochs.keys():
            epoch_start = frame_count
            for filename in epochs[epoch]["tiff_files"]:
                epoch_name = "_".join(
                    os.path.basename(filename).split("_")[:-1]
                )
                with ScanImageTiffReader(filename) as reader:
                    image_shape = tuple(reader.shape())
                    if image_shape[1:] != tuple(frame_shape):
                        raise ValueError(
                            f"{filename} has frames of shape "
                            f"{image_shape[1:]}; expected "
                            f"{tuple(frame_shape)}."
                        )
                    header_data[epoch_name] = reader.metadata()
                    self._write_chunks(reader, outputs, frame_count)
                trial_locations[os.path.basename(filename)] = [
                    frame_count,
                    frame_count + image_shape[0] - 1,
                ]
                frame_count += image_shape[0]
            epoch_location[epoch_name] = [epoch_start, frame_count - 1]
        for path, _ in outputs:
            self.write_final_output(
                path,
                trial_locations=json.dumps(trial_locations),
                epoch_locations=json.dumps(epoch_location),
                epoch_filenames=json.dumps(epochs),
                metadata=json.dumps(header_data),
            )
        total_time = dt.now() - start_time
        logging.info("Time to cache %s seconds", total_time.total_seconds())
        if image_shape is None:
            raise ValueError("No tiff files were processed")
        return image_shape

    def _write_chunks(
        self,
        reader: ScanImageTiffReader,
        outputs: List[Tuple[Path, slice]],
        first_frame: int,
    ) -> None:
        """Append one open tiff file's frames to every output.

        Parameters
        ----------
        reader : ScanImageTiffReader
            The open tiff file.
        outputs : list of (Path, slice)
            Output HDF5 path and the rows of each frame it holds.
        first_frame : int
            Index in the outputs of the file's first frame.
        """
        n_frames = reader.shape()[0]
        for beg in range(0, n_frames, _CHUNK_FRAMES):
            end = min(beg + _CHUNK_FRAMES, n_frames)
            chunk = reader.data(beg=beg, end=end)
            for path, rows in outputs:
                self.write_images(chunk[:, rows, :], first_frame + beg, path)

    def _plane_outputs(self) -> List[Tuple[Path, slice]]:
        """Each plane's output HDF5 path and rows of the raw frame.

        Without a frame layout the input must hold one plane, which takes
        whole frames. Creates each plane's output directory.

        Returns
        -------
        list of (Path, slice)
            One entry per plane, in plane id order.

        Raises
        ------
        ValueError
            If the metadata lists no planes, or several planes without a
            frame layout.
        """
        fov_ids = self.metadata.fov_ids
        layout = self.metadata.frame_layout
        if not fov_ids:
            raise ValueError(
                f"No imaging planes found in {self.input_dir}; cannot "
                "derive the Bergamo output name. Check that the "
                "acquisition/session metadata defines an imaging FOV/plane."
            )
        if layout is None and len(fov_ids) > 1:
            raise ValueError(
                f"The metadata lists {len(fov_ids)} planes but no "
                "frame_layout saying which rows of each frame hold each "
                "plane."
            )
        if layout is None:
            planes = [(fov_ids[0], slice(None))]
        else:
            planes = [
                (strip.fov_id, slice(strip.row_start, strip.row_stop))
                for strip in layout.strips
            ]
        outputs = []
        for fov_id, rows in planes:
            plane_dir = self.output_dir / fov_id
            plane_dir.mkdir(exist_ok=True)
            outputs.append((plane_dir / f"{fov_id}.h5", rows))
        return outputs

    def run_converter(self) -> Tuple[Path, ...]:
        """Convert the epochs' tiff files to one HDF5 file per plane.

        Each plane is written to ``<output_dir>/<plane id>/<plane id>.h5``.
        With a frame layout, each plane holds its rows of every frame;
        otherwise the single plane holds whole frames.

        Returns
        -------
        tuple of Path
            The HDF5 files written, in plane id order.
        """
        outputs = self._plane_outputs()
        layout = self.metadata.frame_layout
        epochs = self._discover_tiff_epochs()
        frame_shape = (
            self._get_image_dim()
            if layout is None
            else (layout.frame_height, layout.frame_width)
        )
        self.write_planes(epochs, outputs, frame_shape)
        return tuple(path for path, _ in outputs)

    @classmethod
    def from_args(cls, args: List[str]) -> "BergamoTiffStitcher":
        """Construct a stitcher from command line arguments.

        Parameters
        ----------
        args : list of str
            CLI arguments. Expects ``--input-dir`` (tiff directory; its
            parent is searched for v1 ``session.json`` or v2
            ``acquisition.json``), and optionally ``--output-dir``
            (defaults to input directory) and ``--metadata-dir``
            (overrides where metadata files are looked up; defaults to
            ``input-dir.parent``).
        """

        parser = argparse.ArgumentParser()
        parser.add_argument(
            "-i",
            "--input-dir",
            required=True,
            type=str,
            help="directory containing the tiff files to stitch",
        )
        parser.add_argument(
            "-o",
            "--output-dir",
            required=False,
            default=None,
            type=str,
            help="directory to write outputs into",
        )
        parser.add_argument(
            "-m",
            "--metadata-dir",
            required=False,
            default=None,
            type=str,
            help=(
                "directory to search for acquisition.json / session.json"
                " and data_description.json (defaults to input-dir.parent)"
            ),
        )
        job_args = parser.parse_args(args)

        input_dir = Path(job_args.input_dir)
        output_dir = (
            Path(job_args.output_dir) if job_args.output_dir else input_dir
        )
        metadata_dir = (
            Path(job_args.metadata_dir)
            if job_args.metadata_dir
            else input_dir.parent
        )
        metadata = load_converter_metadata(metadata_dir)
        job_settings = BergamoSettings(
            input_dir=input_dir,
            output_dir=output_dir,
        )
        return cls(job_settings, metadata=metadata)
