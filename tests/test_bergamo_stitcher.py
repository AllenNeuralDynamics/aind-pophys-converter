"""Tests for the BergamoTiffStitcher class"""

import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import h5py
import numpy as np

import tifffile
from aind_pophys_metadata import FrameLayout, PlaneStrip

from aind_pophys_converter import bergamo_stitcher
from aind_pophys_converter.bergamo_stitcher import (
    BergamoSettings,
    BergamoTiffStitcher,
)
from aind_pophys_converter.utils.metadata_utils import (
    ConverterMetadata,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _make_settings(
    input_dir: Path, output_dir: Path, debug: bool = False
) -> BergamoSettings:
    """Return a BergamoSettings with sensible defaults for testing."""
    return BergamoSettings(
        input_dir=input_dir,
        output_dir=output_dir,
        debug=debug,
    )


def _make_metadata(
    instrument_id: str = "Bergamo",
    epoch_stems: tuple = (),
) -> ConverterMetadata:
    """Build a ConverterMetadata stub for stitcher tests (single plane)."""
    return ConverterMetadata(
        instrument_id=instrument_id,
        fov_ids=("plane_0",),
        dataset_name="bergamo-test",
        subject_id="000000",
        epoch_stems=epoch_stems,
    )


class TestBergamoTiffStitcher(unittest.TestCase):
    """Test cases for BergamoTiffStitcher class."""

    def setUp(self) -> None:
        """Set up test environment."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.temp_dir.name) / "input"
        self.output_dir = Path(self.temp_dir.name) / "output"
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

        self.acquisition_file = self.input_dir / "acquisition.json"
        self.acquisition_file.write_text(
            json.dumps(
                {
                    "schema_version": "2.4.0",
                    "subject_id": "000000",
                    "acquisition_start_time": "2025-05-17T10:00:00-07:00",
                    "acquisition_end_time": "2025-05-17T12:00:00-07:00",
                    "instrument_id": "Bergamo",
                    "acquisition_type": "Other",
                    "data_streams": [],
                    "stimulus_epochs": [],
                }
            )
        )
        self.dd_file = self.input_dir / "data_description.json"
        self.dd_file.write_text(json.dumps({"name": "bergamo-test"}))

        self.tiff_files = ["test_tiff_00001.tif", "test_tiff_00002.tif"]
        self.settings = _make_settings(self.input_dir, self.output_dir)
        self.metadata = _make_metadata()

    def test_run_converter_empty_planes_raises(self) -> None:
        """run_converter fails fast when metadata has no planes."""
        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=replace(self.metadata, fov_ids=()),
        )
        with self.assertRaises(ValueError) as cm:
            stitcher.run_converter()
        self.assertIn("No imaging planes", str(cm.exception))

    def tearDown(self) -> None:
        """Clean up after tests."""
        self.temp_dir.cleanup()

    @patch("aind_pophys_converter.bergamo_stitcher.ScanImageTiffReader")
    def test_run_converter_creates_hdf5(self, mock_reader: MagicMock) -> None:
        """Test that run_converter creates an HDF5 file with the
        expected structure.
        """
        mock_instance = Mock()
        mock_reader.return_value = mock_instance
        mock_instance.__enter__ = Mock(return_value=mock_instance)
        mock_instance.__exit__ = Mock(return_value=None)
        mock_instance.data.return_value = np.zeros((5, 10, 10), dtype=np.int16)
        mock_instance.metadata.return_value = "Test metadata"
        mock_instance.shape.return_value = (5, 10, 10)

        for fname in self.tiff_files:
            (self.input_dir / fname).touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("test_tiff",)),
        )
        output_path = stitcher.run_converter()

        self.assertTrue(os.path.exists(output_path[0]))
        with h5py.File(output_path[0], "r") as f:
            self.assertIn("data", f)
            self.assertIn("trial_locations", f)
            self.assertIn("epoch_locations", f)
            self.assertIn("epoch_filenames", f)
            self.assertIn("metadata", f)
            self.assertEqual(f["data"].shape[1:], (10, 10))

    def test_write_planes_no_frames_raises(self) -> None:
        """write_planes fails fast when no frames were written."""
        stitcher = BergamoTiffStitcher(self.settings, metadata=self.metadata)
        outputs = [(self.output_dir / "empty.h5", slice(None))]
        with self.assertRaises(ValueError) as cm:
            stitcher.write_planes({}, outputs, (10, 10))
        self.assertIn("No tiff files were processed", str(cm.exception))

    def test_several_planes_without_layout_raises(self) -> None:
        """A multi-plane input must say where each plane sits."""
        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=replace(self.metadata, fov_ids=("VISp_0", "VISp_1")),
        )
        with self.assertRaises(ValueError) as cm:
            stitcher.run_converter()
        self.assertIn("frame_layout", str(cm.exception))

    def test_from_args_creates_stitcher(self) -> None:
        """from_args builds a stitcher; metadata-dir defaults to parent."""
        # Stage a fixture layout under <tmp>/parent/{metadata files, pophys/}
        # so that from_args can locate the metadata.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            parent = tmp_path / "parent"
            parent.mkdir()
            shutil.copy(
                FIXTURES / "synthetic" / "v2" / "acquisition.json", parent
            )
            shutil.copy(
                FIXTURES / "synthetic" / "v2" / "data_description.json", parent
            )
            pophys = parent / "pophys"
            pophys.mkdir()
            args = ["--input-dir", str(pophys)]
            stitcher = BergamoTiffStitcher.from_args(args)
            self.assertIsInstance(stitcher, BergamoTiffStitcher)
            self.assertEqual(stitcher.input_dir, pophys)
            self.assertEqual(stitcher.metadata.subject_id, "000000")

    def test_from_args_with_metadata_dir(self) -> None:
        """from_args honors an explicit --metadata-dir override."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            meta_dir = tmp_path / "meta"
            meta_dir.mkdir()
            shutil.copy(
                FIXTURES / "synthetic" / "v1" / "session.json", meta_dir
            )
            shutil.copy(
                FIXTURES / "synthetic" / "v1" / "data_description.json",
                meta_dir,
            )
            tiffs = tmp_path / "tiffs"
            tiffs.mkdir()
            args = [
                "--input-dir",
                str(tiffs),
                "--output-dir",
                str(tmp_path / "out"),
                "--metadata-dir",
                str(meta_dir),
            ]
            stitcher = BergamoTiffStitcher.from_args(args)
            # v1 fixture instrument_id is MESO.1 (not actually a Bergamo
            # rig — this test only confirms the wiring works)
            self.assertEqual(stitcher.metadata.instrument_id, "MESO.1")

    def test_discover_tiff_epochs_groups_by_stem(self) -> None:
        """Test that tiff files are grouped by stem and sorted numerically."""
        files = [
            "spont_00003.tif",
            "spont_00001.tif",
            "spont_00002.tif",
            "spontpost_00001.tif",
        ]
        for fname in files:
            (self.input_dir / fname).touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont", "spontpost")),
        )
        result = stitcher._discover_tiff_epochs()

        self.assertIn("spont", result)
        self.assertIn("spontpost", result)
        self.assertEqual(len(result["spont"]["tiff_files"]), 3)
        self.assertEqual(len(result["spontpost"]["tiff_files"]), 1)
        # Sorted by numeric suffix
        basenames = [
            os.path.basename(f) for f in result["spont"]["tiff_files"]
        ]
        self.assertEqual(
            basenames,
            ["spont_00001.tif", "spont_00002.tif", "spont_00003.tif"],
        )

    def test_discover_tiff_epochs_orders_by_metadata_start_time(self) -> None:
        """Epochs concatenate in metadata (start-time) order, not alphabet.

        ``spontpost`` is acquired before ``spont`` (metadata order), but
        sorts after it alphabetically. The returned dict must follow the
        metadata order; a filename sort would reverse the two.
        """
        for stem in ("spont", "spontpost"):
            (self.input_dir / f"{stem}_00001.tif").touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spontpost", "spont")),
        )
        result = stitcher._discover_tiff_epochs()

        self.assertEqual(list(result.keys()), ["spontpost", "spont"])

    def test_discover_tiff_epochs_ignores_stems_absent_from_metadata(
        self,
    ) -> None:
        """Disk stems no epoch names are ignored, not stitched."""
        for stem in ("spont", "extra"):
            (self.input_dir / f"{stem}_00001.tif").touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont",)),
        )
        result = stitcher._discover_tiff_epochs()

        self.assertEqual(list(result.keys()), ["spont"])

    def test_discover_tiff_epochs_no_epoch_stems_raises(self) -> None:
        """No stimulus epochs in the metadata fails fast."""
        for stem in ("spont", "spontpost"):
            (self.input_dir / f"{stem}_00001.tif").touch()

        stitcher = BergamoTiffStitcher(self.settings, metadata=self.metadata)
        with self.assertRaises(ValueError) as cm:
            stitcher._discover_tiff_epochs()
        self.assertIn("No stimulus epochs", str(cm.exception))

    def test_discover_tiff_epochs_missing_epoch_files_raises(self) -> None:
        """An epoch whose tiff files are absent on disk fails fast."""
        (self.input_dir / "spont_00001.tif").touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont", "spontpost")),
        )
        with self.assertRaises(ValueError) as cm:
            stitcher._discover_tiff_epochs()
        self.assertIn("spontpost", str(cm.exception))

    def test_discover_tiff_epochs_excludes_stack(self) -> None:
        """Files no epoch names ('stack') are excluded from the result."""
        (self.input_dir / "spont_00001.tif").touch()
        (self.input_dir / "stack_00001.tif").touch()
        (self.input_dir / "stack_00002.tif").touch()

        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont",)),
        )
        result = stitcher._discover_tiff_epochs()

        self.assertIn("spont", result)
        self.assertNotIn("stack", result)

    def test_discover_tiff_epochs_no_tiffs_raises(self) -> None:
        """An epoch with an empty input directory raises ValueError."""
        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont",)),
        )
        with self.assertRaises(ValueError):
            stitcher._discover_tiff_epochs()

    def test_discover_tiff_epochs_only_stack_raises(self) -> None:
        """An epoch present only as 'stack' files raises ValueError."""
        (self.input_dir / "stack_00001.tif").touch()
        stitcher = BergamoTiffStitcher(
            self.settings,
            metadata=_make_metadata(epoch_stems=("spont",)),
        )
        with self.assertRaises(ValueError):
            stitcher._discover_tiff_epochs()

    def test_discover_tiff_epochs_debug_limits_to_one_file(self) -> None:
        """Test that debug=True clips each epoch to its first tiff file."""
        for stem in ("spont", "spontpost"):
            for i in range(1, 4):
                (self.input_dir / f"{stem}_0000{i}.tif").touch()

        debug_settings = _make_settings(
            self.input_dir, self.output_dir, debug=True
        )
        stitcher = BergamoTiffStitcher(
            debug_settings,
            metadata=_make_metadata(epoch_stems=("spont", "spontpost")),
        )
        result = stitcher._discover_tiff_epochs()

        self.assertEqual(len(result["spont"]["tiff_files"]), 1)
        self.assertEqual(len(result["spontpost"]["tiff_files"]), 1)
        # First file of each epoch is kept
        self.assertIn("spont_00001.tif", result["spont"]["tiff_files"][0])
        self.assertIn(
            "spontpost_00001.tif", result["spontpost"]["tiff_files"][0]
        )


#: A 10-row frame holding two 4-row planes around a 2-row gap.
_LAYOUT = FrameLayout(
    frame_height=10,
    frame_width=3,
    strips=(PlaneStrip("plane_0", 0, 4), PlaneStrip("plane_1", 6, 10)),
)


class TestFrameLayoutConversion(unittest.TestCase):
    """Frames holding several planes are split into one HDF5 per plane."""

    def setUp(self) -> None:
        """Write two headerless tiff files of one epoch."""
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.input_dir = root / "pophys"
        self.output_dir = root / "results"
        self.input_dir.mkdir()
        self.output_dir.mkdir()
        rng = np.random.default_rng(0)
        self.movies = []
        for number, n_frames in ((1, 5), (2, 3)):
            movie = rng.integers(-100, 100, (n_frames, 10, 3), dtype=np.int16)
            tifffile.imwrite(
                self.input_dir / f"spont_{number:05d}.tif",
                movie,
                bigtiff=True,
                photometric="minisblack",
                metadata=None,
            )
            self.movies.append(movie)

    def stitcher(self, layout: FrameLayout = _LAYOUT) -> BergamoTiffStitcher:
        """A stitcher over the written files with the given layout.

        Parameters
        ----------
        layout : FrameLayout, optional
            Frame layout stated by the metadata.

        Returns
        -------
        BergamoTiffStitcher
            The stitcher.
        """
        metadata = ConverterMetadata(
            instrument_id=None,
            fov_ids=tuple(s.fov_id for s in layout.strips),
            epoch_stems=("spont",),
            frame_layout=layout,
        )
        return BergamoTiffStitcher(
            _make_settings(self.input_dir, self.output_dir), metadata
        )

    @patch.object(bergamo_stitcher, "_CHUNK_FRAMES", 2)
    def test_each_plane_holds_its_rows(self) -> None:
        """Every frame's strip rows land in that plane's file, in order."""
        paths = self.stitcher().run_converter()
        self.assertEqual(
            paths,
            tuple(
                self.output_dir / fov / f"{fov}.h5"
                for fov in ("plane_0", "plane_1")
            ),
        )
        movie = np.concatenate(self.movies)
        for path, rows in zip(paths, (slice(0, 4), slice(6, 10))):
            with h5py.File(path, "r") as f:
                np.testing.assert_array_equal(f["data"][()], movie[:, rows])
                trials = json.loads(f["trial_locations"][0])
                epochs = json.loads(f["epoch_locations"][0])
                header = json.loads(f["metadata"][0])
            self.assertEqual(
                trials,
                {"spont_00001.tif": [0, 4], "spont_00002.tif": [5, 7]},
            )
            self.assertEqual(epochs, {"spont": [0, 7]})
            self.assertEqual(header, {"spont": ""})

    def test_frames_must_match_the_layout(self) -> None:
        """A file whose frames differ from the stated size fails."""
        layout = FrameLayout(
            frame_height=12, frame_width=3, strips=_LAYOUT.strips
        )
        with self.assertRaises(ValueError) as cm:
            self.stitcher(layout).run_converter()
        self.assertIn("expected (12, 3)", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
