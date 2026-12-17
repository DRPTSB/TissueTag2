import json
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
from collections import OrderedDict

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps, ImageColor
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection
import h5py
import gzip
import tifffile
import xml.etree.ElementTree as ET

ObjectVersion = 2.0

@dataclass
class TissueTagAnnotation:
    image: np.ndarray
    source_ppm: float|int
    ppm: float|int
    flipped_y: bool
    label_image: Optional[np.ndarray] = None
    # Note that value 0 in label_image is a special value to indicate no annotation has been assigned
    annotation_map: Optional[dict] = None
    positions: Optional[pd.DataFrame] = None
    uns: Optional[dict] = None
    version: float = ObjectVersion

    def save_annotation(self, file_path):
        """
        Saves the TissueTagAnnotation object into HDF5 file.

        Parameters
        ----------
        file_path : str
            Path to the HDF5 file.
        """
        with h5py.File(file_path, 'w') as f:
            if self.image is not None:
                f.create_dataset('image', data=self.image, compression='gzip')
            if self.source_ppm is not None:
                f.create_dataset('source_ppm', data=self.source_ppm)
            if self.ppm is not None:
                f.create_dataset('ppm', data=self.ppm)
            if self.flipped_y is not None:
                f.create_dataset('flipped_y', data=self.flipped_y)
            if self.label_image is not None:
                f.create_dataset('label_image', data=self.label_image, compression='gzip')
            if self.annotation_map is not None:
                f.create_dataset('annotation_map', data=json.dumps(self.annotation_map))
            if self.uns is not None:
                f.create_dataset('uns', data=json.dumps(self.uns))
            f.create_dataset('version', data=self.version)
        if self.positions is not None:
            self.positions.to_hdf(file_path, key="positions", mode="a")


    def update_annotation_map(self, new_annotation_map: dict) -> None:
        """
        Updates the annotation_map in the TissueTagAnnotation object together with the values in label_image in place.

        Requires all keys in existing annotation_map to be present in new_annotation_map.

        Parameters
        ----------
        new_annotation_map : dict
            The new annotation map to update the TissueTagAnnotation with.
        """
        print("Updating annotation_map...")
        if self.label_image is None:
            self.annotation_map = new_annotation_map
        elif self.annotation_map is None:
            raise ValueError("annotation_map is None, so label_image values cannot be remapped.")
        else:
            new_annotation_map = OrderedDict(new_annotation_map)

            old_keys = list(self.annotation_map.keys())
            new_keys = list(new_annotation_map.keys())

            if "unassigned" in old_keys:
                if "unassigned" not in new_keys:
                    new_annotation_map["unassigned"] = self.annotation_map["unassigned"]
                # Force "unassigned" to always be the first key
                new_annotation_map.move_to_end("unassigned", last=False)
                new_keys = list(new_annotation_map.keys())

            missing_keys = set(old_keys) - set(new_keys)
            if missing_keys:
                raise ValueError(f"new_annotation_map is missing existing keys: {missing_keys}")

            print("Updating label_image...")
            new_key_to_idx = {key: idx for idx, key in enumerate(new_keys)}

            # label_image value 0 always means "no annotation assigned at all"
            # (different from "unassigned", which if present will be 1)
            lut = np.zeros(len(old_keys) + 1, dtype=self.label_image.dtype)
            for idx, key in enumerate(old_keys):
                lut[idx + 1] = new_key_to_idx[key] + 1

            np.take(lut, self.label_image, out=self.label_image)

            self.annotation_map = new_annotation_map
        print("Done")


def load_annotation(file_path):
    """
    Loads the TissueTagAnnotation object from an HDF5 file.

    Parameters
    ----------
    file_path : str
        Path to the HDF5 file.

    Returns
    -------
    TissueTagAnnotation
        The loaded TissueTagAnnotation object.
    """
    with h5py.File(file_path, 'r') as f:
        image = f['image'][:] if 'image' in f else None
        source_ppm = f['source_ppm'][()] if 'source_ppm' in f else None
        ppm = f['ppm'][()] if 'ppm' in f else None
        flipped_y = f['flipped_y'][()] if 'flipped_y' in f else None
        label_image = f['label_image'][:] if 'label_image' in f else None
        annotation_map = json.loads(f['annotation_map'][()]) if 'annotation_map' in f else None
        positions = None
        if 'positions' in f:
            positions = pd.read_hdf(file_path, key="positions")
        uns = json.loads(f['uns'][()]) if 'uns' in f else None
        version = f['version'][()] if 'version' in f else None

    if version is None or version < ObjectVersion:
        print(f'> Loading an older version of TissueTagAnnotation object...')

    # Required
    missing_required = []
    if image is not None:
        print(f'> loaded image - size - {str(image.shape)}')
    else:
        missing_required.append("image")
    if source_ppm is not None:
        print(f'> loaded source ppm: {source_ppm}')
    else:
        missing_required.append("source ppm")
    if ppm is not None:
        print(f'> loaded ppm: {ppm}')
    else:
        missing_required.append("ppm")
    if flipped_y is not None:
        print(f'> loaded flipped y: {flipped_y}')
    else:
        missing_required.append("flipped y")

    if missing_required:
        print(f"!!! Warning: saved object contains missing fields required in latest object: {",".join(missing_required)}")

    # Optional
    if label_image is not None:
        print(f'> loaded label image - size - {str(label_image.shape)}')
    if annotation_map is not None:
        print('> loaded annotation map:')
        print(annotation_map)
    if positions is not None:
        print('> loaded positions')
    if uns is not None:
        print('> loaded uns')

    return TissueTagAnnotation(image, source_ppm, ppm, flipped_y, label_image, annotation_map, positions, uns)


def extract_ppm(tiff_file):
    """Extracts Pixels Per Micron (PPM) from OME-TIFF metadata or standard TIFF tags. Raises an error if no valid
    PPM is found.

    Parameters
    ----------
    tiff_file : str
        Path to the TIFF file.

    Returns
    -------
    float
        Pixels per micron (PPM).
    """

    unit_to_microns = {
        "m": 1e6,
        "mm": 1000.0,
        "um": 1.0,
        "µm": 1.0,  # micro sign (U+00B5)
        "μm": 1.0,  # Greek letter mu (U+03BC), which looks identical but is a different character
        "nm": 0.001,
        "pm": 0.000001,
    }

    with tifffile.TiffFile(tiff_file) as tif:
        # Parse OME-TIFF tags
        if tif.ome_metadata:
            root = ET.fromstring(tif.ome_metadata)

            for elem in root.iter():
                if elem.tag.endswith("Pixels") and "PhysicalSizeX" in elem.attrib:
                    size_x = float(elem.attrib["PhysicalSizeX"])
                    unit = elem.attrib.get("PhysicalSizeXUnit", "µm").strip()

                    if unit.lower() not in unit_to_microns:
                        raise ValueError(f"Unsupported PhysicalSizeXUnit '{unit}' in {tiff_file}")
                    microns_per_px = size_x * unit_to_microns[unit.lower()]
                    ppm = 1.0 / microns_per_px
                    return ppm

        # Parse standard TIFF tags
        page = tif.pages[0]
        x_res_tag = page.tags.get("XResolution")
        unit_tag = page.tags.get("ResolutionUnit")

        if x_res_tag:
            res_val = x_res_tag.value
            px_per_unit = (
                res_val[0] / res_val[1]
                if isinstance(res_val, tuple)
                else float(res_val)
            )
            unit_code = unit_tag.value if unit_tag else 1

            if unit_code == 3:  # px/cm -> convert cm to µm (1 cm = 10,000 µm)
                ppm = px_per_unit / 10000.0
                return ppm
            elif unit_code == 2:  # px/inch -> convert inch to µm (1 in = 25,400 µm)
                ppm = px_per_unit / 25400.0
                return ppm

        raise ValueError("No spatial resolution metadata found")


def _open_and_resize_image(path, ppm_image, ppm_out = None):
    """
    Opens an image from disk and resize based on the ppm_out value. TIFF/OME-TIFF files are opened with tifffile,
    loading the smallest pyramid level that is still at or above ppm_out (if the file is pyramidal), so the image
    is only ever downsampled. All other formats are opened directly with Pillow.

    Parameters
    ----------
    path : str or Path
        Path to the image.
    ppm_image : float
        Pixels per microns of the input image.
    ppm_out : float, optional
        Pixels per microns of the output image. If not provided, the image is returned at its native resolution.

    Returns
    -------
    PIL.Image.Image
        The loaded image.
    float
        Pixels per microns of the loaded image.
    int, int
        Full width and height of the image at its native resolution.
    """

    # Read in the image
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tf:
            im_meta = tf.pages[0]
            full_width, full_height = im_meta.imagewidth, im_meta.imagelength

            # calculate ppm for each pyramidal layer
            widths = [im_meta.imagewidth] + ([page.imagewidth for page in im_meta.pages] if im_meta.pages else [])
            pyramidal_ppm = (np.array(widths) / widths[0]) * ppm_image

            # select the highest pyramidal layer to load
            # (levels are ordered from the largest to the smallest)
            valid_pyramidal_ppm = pyramidal_ppm if ppm_out is None else pyramidal_ppm[pyramidal_ppm >= ppm_out]
            if ppm_out is None or len(valid_pyramidal_ppm) == 0:
                # ppm_out is None: keep native resolution. No valid level: ppm_out is above the native resolution,
                # so the full resolution level is loaded and upsampled.
                pyramid_layer = 0
                if ppm_out is not None:
                    print(f'ppm_out ({ppm_out}) is higher than the native resolution of the image ({ppm_image}), '
                          f'the image will be upsampled.')
            else:
                pyramid_layer = len(valid_pyramidal_ppm)-1
            ppm_image = pyramidal_ppm[pyramid_layer]
            im =  Image.fromarray(tifffile.imread(path, is_ome=False, level=pyramid_layer))
    else:
        im = Image.open(path)
        full_width, full_height = im.size

    # Resize the image if user supplies a ppm_out value
    if ppm_out is None:
        ppm_out = ppm_image
    else:
        width, height = im.size
        new_size = (int(width / ppm_image * ppm_out), int(height / ppm_image * ppm_out))
        im = im.resize(new_size, Image.Resampling.LANCZOS)

    return im, ppm_out, full_width, full_height


def _read_image_core(
    image,
    full_size,
    ppm_fullres,
    ppm_out,
    flip_y_axis,
    annotation_file,
    positions,
    positions_x_col,
    positions_y_col,
    plot,
    plot_kwargs = None,
) -> TissueTagAnnotation:
    """
    Reads an H&E or fluorescent image and returns the image with optional enhancements. This is the shared
    core used by read_visium/read_visium_hd/read_xenium/read_image, which load their own image/positions and
    pass them in via the `image`/`full_size`/`positions` parameters.

    Parameters
    ----------
    image : PIL.Image.Image or numpy.ndarray
        A pre-loaded image.
    full_size : tuple
        (width, height) of `image` at its native/full resolution, to correctly map `annotation_file` coordinates.
    ppm_fullres : float
        Pixels per microns of the input image.
    ppm_out : float
        Pixels per microns of the output image.
    flip_y_axis: bool
        Whether to flip the y-axis when loading in the image.
    annotation_file: str
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath
         GeoJSON output.
    positions : str, Path or pandas.DataFrame
        Spot/cell/point positions, either as a DataFrame, or a path to a CSV/TSV/Parquet file to load. Must
        contain the `positions_x_col`/`positions_y_col` columns, holding coordinates in full-resolution pixels
        (i.e. at `ppm_fullres`; pass ppm_fullres=1 for coordinates in microns). Returned in the output TissueTagAnnotation with `pxl_col`/`pxl_row` columns
        added (in output pixel space), regardless of `plot`/`plot_kwargs`.
    positions_x_col, positions_y_col : str
        Column names to read x/y coordinates from in `positions`.
    plot : boolean
        if to plot the loaded image.
    plot_kwargs : dict, optional
        If provided, `plot` uses plot_10x_spatial_image (with `positions` overlaid) instead of a plain imshow,
        passing these as extra keyword arguments. Used internally by read_visium/read_visium_hd/read_xenium/
        read_image; ignored otherwise (a plain imshow is used when calling read_image_core directly).

    Returns
    -------
    TissueTagAnnotation
        TissueTagAnnotation object containing the H&E or fluorescent image
    """

    # image is already at the desired ppm_out, nothing to resize
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    full_width, full_height = full_size

    im = im.convert("RGBA")

    im = np.array(im)
    if flip_y_axis:
        im = np.flipud(im)

    if positions is not None:
        if isinstance(positions, (str, Path)):
            positions_path = Path(positions)
            if positions_path.suffix == '.parquet':
                positions = pd.read_parquet(positions_path)
            else:
                positions = pd.read_csv(positions_path, sep='\t' if positions_path.suffix == '.tsv' else ',',
                                        index_col=0)
        else:
            positions = positions.copy()
        positions["pxl_col"] = positions[positions_x_col] / ppm_fullres * ppm_out
        if flip_y_axis:
            positions["pxl_row"] = (im.shape[0] - 1) - positions[positions_y_col] / ppm_fullres * ppm_out
        else:
            positions["pxl_row"] = positions[positions_y_col] / ppm_fullres * ppm_out

    if plot:
        if plot_kwargs is not None:
            plot_10x_spatial_image(im, positions, ppm_out, **plot_kwargs)
        else:
            plt.figure(dpi=100)
            plt.imshow(im,origin='lower')
            plt.show()

    if annotation_file:
        height, width = im.shape[:2]
        label_image, annotation_map = import_geojson_annotation(annotation_file, (full_width, full_height),
                                                                (width, height), flip_y_axis=flip_y_axis)
    else:
        label_image, annotation_map = None, None

    return TissueTagAnnotation(image=im, source_ppm=ppm_fullres, ppm=ppm_out, flipped_y=flip_y_axis, label_image=label_image, annotation_map=annotation_map, positions=positions)


def read_image(
    path,
    ppm_image = None,
    ppm_out = 1,
    contrast_factor = 1,
    background_image_path = None,
    flip_y_axis = False,
    annotation_file = None,
    positions = None,
    positions_x_col = 'x',
    positions_y_col = 'y',
    plot = True,
    plot_kwargs = None,
) -> TissueTagAnnotation:
    """
    Reads an H&E or fluorescent image and returns the image with optional enhancements. If
    `background_image_path` is provided, it is combined with `path` into a virtual H&E (vH&E) image using
    `simonson_vHE` before further processing. Delegates to `_read_image_core` for the shared
    flip/positions/annotation/plot logic.

    Parameters
    ----------
    path : str
        Path to the image. The image must be in a format supported by Pillow, or a TIFF/OME-TIFF (read with
        tifffile). Refer to https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html for the
        list of formats supported by Pillow.
    ppm_image : float, optional
        Pixels per microns of the input image. If not provided, this will be extracted from the image
        metadata. If the metadata is not present, an error will be thrown.
    ppm_out : float, optional
        Pixels per microns of the output image. Defaults to 1.
    contrast_factor : int, optional
        Factor to adjust contrast for output image, typically between 2-5. Defaults to 1.
    background_image_path : str, optional
        Path to a background image. If provided, this image and `path` are combined to create a virtual H&E
        (vH&E). If not provided, vH&E will not be performed.
    flip_y_axis: bool, optional
        Whether to flip the y-axis when loading in the image (default: False).
    annotation_file: str, optional
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath GeoJSON output.
    positions : str, Path or pandas.DataFrame, optional
        Spot/cell/point positions, either as a DataFrame, or a path to a CSV/TSV/Parquet file to load. Must
        contain the `positions_x_col`/`positions_y_col` columns, holding coordinates in pixels of the
        full-resolution image at `path` (i.e. at `ppm_image`). Returned in the output TissueTagAnnotation with
        `pxl_col`/`pxl_row` columns added (in output pixel space), regardless of `plot`/`plot_kwargs`.
    positions_x_col, positions_y_col : str, optional
        Column names to read x/y coordinates from in `positions`. Defaults to "x"/"y".
    plot : boolean, optional
        if to plot the loaded image. Defaults to True.
    plot_kwargs : dict, optional
        If provided, `plot` uses plot_10x_spatial_image (with `positions` overlaid) instead of a plain imshow,
        passing these as extra keyword arguments.

    Returns
    -------
    TissueTagAnnotation
        TissueTagAnnotation object containing the H&E or fluorescent image
    """

    def increase_contrast(im):
        # Convert to RGBA and increase contrast (contrast_factor is squared)
        im = im.convert("RGBA")
        if contrast_factor == 1:
            return im
        return ImageEnhance.Contrast(im).enhance(contrast_factor * contrast_factor)

    if ppm_image is None:
        try:
            ppm_image = extract_ppm(path)
        except:
            raise ValueError('could not find ppm in image metadata, please provide ppm_image')
        print('found ppm in image metadata!, its - ' + str(ppm_image))

    im, ppm_out, full_width, full_height = _open_and_resize_image(path, ppm_image, ppm_out)
    im = increase_contrast(im)

    if background_image_path:
        im2, ppm_out2, full_width2, full_height2 = _open_and_resize_image(background_image_path, ppm_image, ppm_out)
        if full_width != full_width2 or full_height != full_height2:
            raise ValueError("Background image dimensions do not match the main image.")

        im2 = increase_contrast(im2)
        # virtual H&E
        im = simonson_vHE(np.array(im), np.array(im2))

    return _read_image_core(
        image=im,
        full_size=(full_width, full_height),
        ppm_fullres=ppm_image,
        ppm_out=ppm_out,
        flip_y_axis=flip_y_axis,
        annotation_file=annotation_file,
        positions=positions,
        positions_x_col=positions_x_col,
        positions_y_col=positions_y_col,
        plot=plot,
        plot_kwargs=plot_kwargs,
    )


def read_visium(
    spaceranger_dir_path,
    use_resolution = 'hires',
    ppm_out = None,
    mapped_image_path = None,
    in_tissue = True,
    flip_y_axis = False,
    annotation_file = None,
    plot = False,
) -> TissueTagAnnotation:
    """
    Reads 10X Visium data from SpaceRanger.

    Parameters
    ----------
    spaceranger_dir_path : str or Path
        Directory containing Visium library data.
    use_resolution : {'hires', 'lowres', 'mapped_res'}, optional
        Desired image resolution. 'mapped_res' refers to the original image that was sent to SpaceRanger
        along with sequencing data. If 'mapped_res' is specified, `mapped_image_path` must also be provided.
        Defaults to 'hires'.
    ppm_out : float, optional
        Used when working with full resolution images ('mapped_res') to resize the full image to a specified pixels per
        microns.
    mapped_image_path : str, optional
        Path to the full resolution image used as input for SpaceRanger. This must be specified if `use_resolution` is
        set to 'mapped_res'.
    in_tissue : bool, optional
        Whether to include only tissue bins (default: True).
    flip_y_axis: bool, optional
        Whether to flip the y-axis when loading in the image (default: False).
    annotation_file: str, optional
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath GeoJSON output.
    plot : bool, optional
        Whether to plot the output image (default: False).


    Returns
    -------
    TissueTagAnnotation
        TissueTagAnnotation object containing the visium image and positions of the spots.
    """


    spaceranger_spatial_path = Path(spaceranger_dir_path) / 'spatial'

    # Load scale factors
    scalefactors_file = spaceranger_spatial_path / 'scalefactors_json.json'
    with open(scalefactors_file, "r") as f:
        scalefactors = json.load(f)

    fullres_ppm = scalefactors['spot_diameter_fullres'] / 55 # Harcoded as visium has a fixed spot size of 55um

    # Load tissue positions future proofing
    tissue_positions_file = next(
        (f for f in [
            spaceranger_spatial_path / "tissue_positions.csv",
            spaceranger_spatial_path / "tissue_positions_list.csv"
        ] if f.exists()),
        None
    )
    if tissue_positions_file is None:
        raise FileNotFoundError(f"No tissue_positions file found in {spaceranger_spatial_path}")
    elif tissue_positions_file.name.endswith("_list.csv"): # Output from space ranger < 2.0
        header = None
        col_names = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']
    else:
        header = 0
        col_names = None
    df = pd.read_csv(tissue_positions_file, header=header, names=col_names).set_index('barcode')

    if in_tissue:
        df = df[df['in_tissue'] > 0]

    # image file paths
    image_files = {
        "mapped_res": mapped_image_path,
        "hires": spaceranger_spatial_path / "tissue_hires_image.png",
        "lowres": spaceranger_spatial_path / "tissue_lowres_image.png",
    }

    if use_resolution == "mapped_res" and mapped_image_path is None:
        raise ValueError("Full resolution image path must be provided.")
    if use_resolution == "mapped_res":
        print('!!! Make sure this mapped_res image is the same one you used as spaceranger input !!!')

    ppm_anno = fullres_ppm * scalefactors[f"tissue_{use_resolution}_scalef"] if use_resolution != "mapped_res" else fullres_ppm # adjust resolution to the image

    im, ppm_out, full_width, full_height = _open_and_resize_image(image_files[use_resolution], ppm_anno, ppm_out)
    if use_resolution != "mapped_res":  # annotation_file is drawn on the original image: scale size back up
        scalef = scalefactors[f"tissue_{use_resolution}_scalef"]
        full_width, full_height = round(full_width / scalef), round(full_height / scalef)

    return _read_image_core(
        image=im,
        full_size=(full_width, full_height),
        ppm_fullres=fullres_ppm,
        ppm_out=ppm_out,
        flip_y_axis=flip_y_axis,
        annotation_file=annotation_file,
        positions=df,
        positions_x_col='pxl_col_in_fullres',
        positions_y_col='pxl_row_in_fullres',
        plot=plot,
        plot_kwargs=dict(target_diameter_um=55, dpi=300, blowup_size_um=250, technology="Visium",
                          image_info="Image resolution: " + use_resolution),
    )

def read_visium_hd(
    spaceranger_dir_path,
    bin_resolution  = '16',
    use_resolution = "hires",
    ppm_out = None,
    mapped_image_path = None,
    in_tissue = True,
    flip_y_axis = False,
    annotation_file = None,
    plot = False,
) -> TissueTagAnnotation:
    """
    Reads 10X Visium HD data from SpaceRanger, including spatial image and metadata.

    Parameters
    ----------
    spaceranger_dir_path : str or Path
        Directory containing Visium HD library data.
    bin_resolution : str or int, optional
        Resolution of the Visium HD bins to use, in microns. Binning level can be - 2, 8 or 16 (as int or str,
        e.g. '02', '8', 16). Defaults to 16.
    use_resolution : {'hires', 'lowres', 'mapped_res'}, optional
        Desired image resolution. 'mapped_res' refers to the original image that was sent to SpaceRanger
        along with sequencing data. If 'mapped_res' is specified, `mapped_image_path` must also be provided.
        Defaults to 'hires'.
    ppm_out : float, optional
        Target resolution in pixels per micron.
    mapped_image_path : str, optional
        Path to the full resolution image used as input for SpaceRanger. This must be specified if `use_resolution` is
        set to 'mapped_res'.
    in_tissue : bool, optional
        Whether to include only tissue bins. Defaults to True.
    flip_y_axis: bool, optional
        Whether to flip the y-axis when loading in the image (default: False).
    annotation_file: str, optional
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath GeoJSON output.
    plot : bool, optional
        Whether to plot the output image. Defaults to False.


    Returns
    -------
    TissueTagAnnotation
        TissueTagAnnotation object containing the visium HD image and positions of the spots.
    """


    bin_um = int(bin_resolution)
    spaceranger_dir_path = Path(spaceranger_dir_path)
    bin_spatial_path = spaceranger_dir_path / 'binned_outputs' / f'square_{bin_um:03d}um' / 'spatial'

    # Load scale factors
    scalefactors_file = bin_spatial_path / 'scalefactors_json.json'
    with open(scalefactors_file, "r") as f:
        scalefactors = json.load(f)

    fullres_ppm = 1/scalefactors["microns_per_pixel"] # get to micron scale from pixels

    # Load tissue positions future proofing
    tissue_positions_file = next(
        (f for f in [
            bin_spatial_path / "tissue_positions.parquet",
            bin_spatial_path / "tissue_positions.csv",
            bin_spatial_path / "tissue_positions_list.csv"
        ] if f.exists()),
        None
    )
    if tissue_positions_file is None:
        raise FileNotFoundError(f"No tissue_positions file found in {bin_spatial_path}")
    elif tissue_positions_file.suffix == ".parquet":
        df = pd.read_parquet(tissue_positions_file).set_index("barcode")
    elif tissue_positions_file.name.endswith("_list.csv"): # headerless format
        col_names = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']
        df = pd.read_csv(tissue_positions_file, header=None, names=col_names).set_index('barcode')
    else:
        df = pd.read_csv(tissue_positions_file).set_index('barcode')

    if in_tissue:
        df = df[df["in_tissue"] > 0]

    # Load images
    spaceranger_spatial_path = spaceranger_dir_path / 'spatial'

    # image file paths
    image_files = {
    "mapped_res": mapped_image_path,
    "hires": spaceranger_spatial_path / "tissue_hires_image.png",
    "lowres": spaceranger_spatial_path / "tissue_lowres_image.png",
    }

    if use_resolution == "mapped_res" and mapped_image_path is None:
        raise ValueError("Full resolution image path must be provided.")
    if use_resolution == "mapped_res":
        print('!!! Make sure this mapped_res image is the same one you used as spaceranger input !!!')

    ppm_anno = fullres_ppm * scalefactors[f"tissue_{use_resolution}_scalef"] if use_resolution != "mapped_res" else fullres_ppm # adjust resolution to the image

    im, ppm_out, full_width, full_height = _open_and_resize_image(image_files[use_resolution], ppm_anno, ppm_out)
    if use_resolution != "mapped_res":  # annotation_file is drawn on the original image: scale size back up
        scalef = scalefactors[f"tissue_{use_resolution}_scalef"]
        full_width, full_height = round(full_width / scalef), round(full_height / scalef)

    return _read_image_core(
        image=im,
        full_size=(full_width, full_height),
        ppm_fullres=fullres_ppm,
        ppm_out=ppm_out,
        flip_y_axis=flip_y_axis,
        annotation_file=annotation_file,
        positions=df,
        positions_x_col='pxl_col_in_fullres',
        positions_y_col='pxl_row_in_fullres',
        plot=plot,
        plot_kwargs=dict(target_diameter_um=bin_um, dpi=300, blowup_size_um=320, technology="VisiumHD",
                          image_info="Image resolution: " + use_resolution),
    )

def read_xenium(
    xeniumranger_dir_path,
    ppm_out = 1,
    image_quantiles = (0.05, 0.999),
    image_output = "fluorescence",
    fluorescence_channels = [0, 1, 2, 3],
    channel_colours = ["#0F73E6", "#F300A5", "#A4A400", "#008A00"],
    flip_y_axis = False,
    annotation_file = None,
    plot = False,
) -> TissueTagAnnotation:
    """
    Reads 10X Xenium data from XeniumRanger, including spatial image and metadata.

    Parameters
    ----------
    xeniumranger_dir_path : str or Path
        Directory containing Xenium library data.
    ppm_out : float, optional
        Target resolution in pixels per micron.
    image_quantiles : tuple, optional
        Quantiles to use for auto-scaling of fluorescence levels.
    image_output : str, optional
        Whether to generate virtual fluorescence image or a virtual H&E image as output.
        If fluorescence is selected, the channels loaded and the colour of the channels will be based on the
        fluorescence_channels and channel_colours parameters.
        If virtualHE is selected, the first channel will be used as the dapi image and
        the remaining channels will be stacked and used as the eosin image.
    fluorescence_channels : list, optional
        List of channels to include in the virtual fluorescence image.
    channel_colours: str or list, optional
        Colours to use for the fluorescence channels. Can be set to "grayscale" or a list of 4 channel colours in hex format.
    flip_y_axis: bool, optional
        Whether to flip the y-axis when loading in the image (default: False).
    annotation_file: str, optional
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath GeoJSON output.
    plot : bool, optional
        Whether to plot the output image. Defaults to False.


    Returns
    -------
    TissueTagAnnotation
        TissueTagAnnotation object containing the Xenium morphology focus image and positions of the spots.
    """

    if image_output not in ["fluorescence", "virtualHE"]:
        raise ValueError("Image output must be 'fluorescence' or 'virtualHE'.")
    if fluorescence_channels is None or len(fluorescence_channels) == 0:
        raise ValueError("Need to specify at least one channel to load.")
    if channel_colours is None:
        raise ValueError("Need to specify channel colours as either 'grayscale' or a list of 4 channel colours in hex.")
    else:
        if not ((type(channel_colours) == str and channel_colours == "grayscale") or
                (type(channel_colours) == list and len(channel_colours) == 4)):
            raise ValueError(
                "Need to specify channel colours as either 'grayscale' or a list of 4 channel colours in hex.")

    xeniumranger_dir_path = Path(xeniumranger_dir_path)

    # Load xenium metadata
    metadata_file = xeniumranger_dir_path / 'experiment.xenium'
    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    fullres_ppm = 1/metadata["pixel_size"] # get to micron scale from pixels

    # Load cell positions
    cell_position = xeniumranger_dir_path / 'cells.csv.gz'
    with gzip.open(cell_position, 'rt') as f:
        df = pd.read_csv(f, index_col=0)

    # Load images
    morphology_path = xeniumranger_dir_path / 'morphology_focus'

    # image file paths
    image_files = sorted([f for f in morphology_path.glob("*.ome.tif") if f.is_file()])
    if not image_files:
        raise FileNotFoundError(f"No morphology focus images (*.ome.tif) found in '{morphology_path}'.")

    if image_output == "virtualHE":
        fluorescence_channels = [1, 2, 3, 0]
        channel_colours = "grayscale"

    stacked_im = None
    for channel in fluorescence_channels:
        im, loaded_ppm, full_width, full_height = _open_and_resize_image(image_files[channel], fullres_ppm, ppm_out)
        im = np.array(im)

        low_quantile, high_quantile = np.quantile(im, q=image_quantiles)
        im = np.clip(im.astype(np.float64), low_quantile, high_quantile)
        im = ((im - low_quantile) / (high_quantile - low_quantile) * 255).astype(np.uint8)

        im = Image.fromarray(im).convert("L")

        if channel_colours != "grayscale":
            im = ImageOps.colorize(im, black="black", white=ImageColor.getcolor(channel_colours[channel], "RGB"))
        im = im.convert("RGBA")

        if stacked_im is None:
            stacked_im = np.array(im)
        else:
            if image_output == "virtualHE" and channel == 0:
                stacked_im = simonson_vHE(np.array(im), stacked_im)
            else:
                stacked_im = np.maximum(stacked_im, np.array(im))

        del(im)

    tt_obj = _read_image_core(
        image=stacked_im,
        full_size=(full_width, full_height),
        ppm_fullres=1, # Special case as the Xenium cells already have the x,y value adjusted to the full resolution
        ppm_out=loaded_ppm,
        flip_y_axis=flip_y_axis,
        annotation_file=annotation_file,
        positions=df,
        positions_x_col="x_centroid",
        positions_y_col="y_centroid",
        plot=plot,
        plot_kwargs=dict(target_diameter_um=0.5, dpi=300, blowup_size_um=320, technology="Xenium",
                          image_info=f"Output type: {image_output}", blowup_marker_multiplier=6),
    )
    tt_obj.source_ppm = fullres_ppm
    return tt_obj


def simonson_vHE(dapi_image, eosin_image):
    """
    Create virtual H&E images using DAPI and eosin images.

    This function is based on the method described in:
    Creating virtual H&E images using samples imaged on a commercial multiplex platform
    Paul D. Simonson, Xiaobing Ren, Jonathan R. Fromm
    doi: https://doi.org/10.1101/2021.02.05.21249150

    Parameters
    ----------
    dapi_image : numpy.ndarray
        DAPI image data.
    eosin_image : numpy.ndarray
        Eosin image data.

    Returns
    -------
    numpy.ndarray
        Virtual H&E image.
    """

    k1 = k2 = 0.001
    background = np.array([0.25, 0.25, 0.25])
    beta_dapi = np.array([9.147, 6.9215, 1.0])
    beta_eosin = np.array([0.1, 15.8, 0.3])

    dapi = dapi_image[:, :, 0, np.newaxis].astype(np.float64)
    eosin = eosin_image[:, :, 0, np.newaxis].astype(np.float64)

    rgb = background + (1 - background) * np.exp(-k1 * beta_dapi * dapi - k2 * beta_eosin * eosin)
    alpha = np.ones(rgb.shape[:2] + (1,))
    new_image = (np.concatenate([rgb, alpha], axis=-1) * 255).astype(np.uint8)

    return new_image


def add_circles(ax, x, y, diameter, colour, alpha=1.0):
    """
    Draws filled circles of a given diameter at the x, y positions.

    Parameters
    ----------
    ax: matplotlib.axes.Axes
        Axes to draw the circles on.
    x, y: array-like
        Centres of the circles, in data (pixel) co-ordinates.
    diameter: float
        Diameter of the circles, in data (pixel) units.
    colour: str
        Fill and edge colour of the circles.
    alpha: float, optional
        Transparency of the circles. Defaults to 1.0.

    Returns
    -------
    None
    """

    # A single EllipseCollection is much faster to draw than one Circle patch per position.
    # units='xy' sizes the circles in data units, so they scale with the image like Circle patches.
    ax.add_collection(EllipseCollection(
        widths=diameter, heights=diameter, angles=0, units='xy',
        offsets=np.column_stack([x, y]), offset_transform=ax.transData,
        facecolors=colour, edgecolors=colour, alpha=alpha,
    ))

    # EllipseCollection only counts the circle centres in the axes limits. Add the circle edges as well, so
    # circles near the image border are fully visible, as they were with Circle patches.
    if len(x) > 0:
        radius = diameter / 2
        ax.update_datalim([(np.min(x) - radius, np.min(y) - radius), (np.max(x) + radius, np.max(y) + radius)])
        ax.autoscale_view()


def plot_10x_spatial_image(
    image: np.ndarray,
    positions: pd.DataFrame,
    ppm: float,
    target_diameter_um: float = 16.0,
    dpi: int = 100,
    blowup_size_um: float = 500.0,
    technology: str = "Visium",
    image_info: str = None,
    blowup_marker_multiplier: float = 0.5
):
    """
    Plots 10x-based spatial data with a blowup region.

    Parameters
    ----------
        image: numpy.ndarray
            Visium image as a NumPy array.
        positions: pandas.DataFrame
            Pandas DataFrame containing spatial coordinates ('pxl_col', 'pxl_row').
        ppm: float
            Image resolution in pixels per micron.
        target_diameter_um: float, optional
            Desired marker diameter in microns. Defaults to 16.0.
        dpi: int, optional
            Figure DPI. Defaults to 100.
        blowup_size_um: float, optional
            Size of the blowup region in microns. Defaults to 500.0.
        image_info: str, optional
            Resolution of the image. Defaults to None.
        blowup_marker_multiplier: float, optional
            Marker size multiplier of the blowup region. Defaults to 0.5.

    Returns
    -------
        None
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), dpi=dpi)

    # --- Main Plot (ax1) ---
    ax1.imshow(image, origin="lower")

    marker_size_pixels = target_diameter_um * ppm

    # Plot each spot as a circle of its real diameter
    add_circles(ax1, positions["pxl_col"], positions["pxl_row"], marker_size_pixels, "green")

    ax1.set_title(f"{technology} Spatial Data (PPM: {ppm:.2f}"
                  f", {'Bin' if 'visium' in technology.lower() else 'Cell centroid'} size: {target_diameter_um}um"
                  f"{', ' + image_info if image_info else ''})")

    # --- Blowup Region (ax2) ---

    # 1. Calculate Center of Data:
    center_x = positions["pxl_col"].mean()
    center_y = positions["pxl_row"].mean()

    # 2. Calculate Blowup Region Boundaries (in pixels):
    blowup_half_size_pixels = (blowup_size_um / 2) * ppm
    x_min = int(center_x - blowup_half_size_pixels)
    x_max = int(center_x + blowup_half_size_pixels)
    y_min = int(center_y - blowup_half_size_pixels)
    y_max = int(center_y + blowup_half_size_pixels)

    # 3.  Handle image boundaries:
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(image.shape[1], x_max)  # image.shape[1] is width
    y_max = min(image.shape[0], y_max)  # image.shape[0] is height

    # 4. Extract the Blowup Region from the Image:
    blowup_im = image[y_min:y_max, x_min:x_max]

    # 5. Plot the Blowup Region:
    ax2.imshow(blowup_im, origin="lower")
    ax2.set_title(f"Blowup ({blowup_size_um}um x {blowup_size_um}um)")

    # 6.  Plot points WITHIN the blowup region on the blowup plot:
    df_blowup = positions[
        (positions["pxl_col"] >= x_min)
        & (positions["pxl_col"] < x_max)
        & (positions["pxl_row"] >= y_min)
        & (positions["pxl_row"] < y_max)
    ]

    df_blowup_adj = df_blowup.copy()
    df_blowup_adj["pxl_col"] -= x_min
    df_blowup_adj["pxl_row"] -= y_min

    marker_size_pixels = (target_diameter_um * ppm)

    # blowup_marker_multiplier scales the circle radius, so double it to get the diameter
    add_circles(ax2, df_blowup_adj["pxl_col"], df_blowup_adj["pxl_row"],
                2 * marker_size_pixels * blowup_marker_multiplier, "green", alpha=0.25)

    # Draw a rectangle on the main plot (ax1)
    rect = matplotlib.patches.Rectangle(
        (x_min, y_min),
        x_max - x_min,
        y_max - y_min,
        linewidth=1,
        edgecolor="red",
        facecolor="none",
    )
    ax1.add_patch(rect)

    # Remove x and y ticks from blowup
    ax2.set_xticks([])
    ax2.set_yticks([])

    plt.tight_layout()
    plt.show()


def import_geojson_annotation(geojson_path, ori_shape, im_shape, sort_features=True, flip_y_axis=False,
                              unassigned_colour="yellow"):
    """
    Converts a GeoJSON FeatureCollection into a 2D matrix using ONLY rasterio.

    Parameters
    ----------
    geojson_path : str
        Path to GeoJSON object containing annotation features. Expects GeoJSON object in the structure of QuPath GeoJSON output.
    ori_shape : tuple
        Shape of the original image used in generating the GeoJSON annotation. Expect tuple of (width, height).
    im_shape : tuple
        Shape of the image stored in TissueTagAnnotation object. Expect tuple of (width, height).
    sort_features : bool, optional
        Whether to sort the features before overlaying the values to label image (default: True).
        This is designed to deal with scenario where there are overlapping annotations.
    flip_y_axis: bool, optional
        Whether to flip the y-axis when loading in the image (default: False).
    unassigned_colour : str, optional
        Color for unassigned pixels. Default is "yellow".


    Returns
    -------
    np.array
        Label image
    dict
        Annotation map
    """

    try:
        from rasterio import features, transform
    except ImportError as e:
        raise ImportError("rasterio is needed for GeoJSON import.") from e

    annotation_geometries = []

    with open(geojson_path, "r") as f:
        geojson_obj = json.load(f)

    annotation_map = OrderedDict({"unassigned": unassigned_colour})
    for feature in geojson_obj['features']:
        geom = feature['geometry']
        props = feature.get('properties', {})

        if geom.get("type") in ("Point", "MultiPoint", "LineString"):
            continue

        classification = props.get("classification", {})
        feat_anno = classification.get("name", "Unclassified")
        feat_colour = classification.get("color", [255,255,255])

        annotation_map[feat_anno] = "#{0:02x}{1:02x}{2:02x}FF".format(*feat_colour)

        # Calculate bounding area
        minx, miny, maxx, maxy = features.bounds(geom)
        bounding_area = (maxx - minx) * (maxy - miny)

        annotation_geometries.append({
            'geom': geom,
            'anno': feat_anno,
            'area': bounding_area
        })

    if sort_features:
        annotation_geometries.sort(key=lambda x: x['area'], reverse=True)

    ori_width, ori_height = ori_shape
    width, height = im_shape

    # Map GeoJSON coordinates (pixels of the original image) onto the pixel grid of the stored image
    out_transform = transform.from_bounds(0, 0, ori_width, ori_height, width, height)

    annotation_class = list(annotation_map.keys())
    shapes_gen = ((item['geom'], annotation_class.index(item['anno'])+1) for item in annotation_geometries)

    label_image = features.rasterize(
        shapes=shapes_gen,
        out_shape=(height, width),  # rasterio expects (rows, columns)
        transform=out_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8
    )

    if not flip_y_axis:
        label_image = np.flipud(label_image)

    return label_image, annotation_map