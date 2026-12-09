====================================
MTG IRS reader: data model and design
====================================

This note records design decisions and open questions for the MTG Infrared
Sounder (IRS) readers. It is intended to be read alongside the EUMETSAT
``MTG IRS level 1 data guide``, the Level 0/1 Format Specification, the Level 1
Algorithm Theoretical Basis Document, the Level 2 Processing Specification,
and the Level 2 release note supplied with the sample data. Product versions
and configurations evolve; the files themselves remain the authority for the
variables they contain.

Current reader scope
--------------------

The initial readers dynamically expose spatial variables found in IRS L1B PC
NetCDF and L2 SVP NetCDF files. L1B PC scores are returned as stored, while L2
variables retain their non-spatial dimensions (for example pressure level,
cloud layer, or emissivity wavenumber). The root L2 pressure vector is attached
to profile arrays as a coordinate. Spatial arrays are lazy and use ``y`` and
``x`` for their spatial dimensions.

The L1B PC products store separate LWIR and MWIR groups. Their score arrays
have dimensions ``dwell_row, dwell_column, global_pc`` or
``dwell_row, dwell_column, local_pc``. ``global_pc_file`` identifies the
associated eigenvector support file. The L1 format specification also
describes 480 x 480 detector-level DC (direct-current) broadband image
radiances. These are intentionally not exposed by the first reader version:
their geolocation is provided at 160 x 160 spatial-sample resolution, and
resampling them would first require valid geolocation matching the 480 x 480
data grid. The first version focuses on the 160 x 160 spectral/PC data, whose
geolocation matches their data grid.

The design below separates what is present in the product from derived
products, and separates per-dwell reading from optional multi-dwell
compositing. Neither spectral reconstruction nor overlap mosaicking should be
silently applied during basic file reading.

PC scores, radiances, and brightness temperatures
-------------------------------------------------

**PC scores are not radiances.** They are compressed, scaled coefficients for
the instrument's spectral measurements. They are useful directly for machine
learning and retrieval applications, but cannot be plotted or interpreted as
spectral radiances without the matching basis and reconstruction operation.
For the global scores, the support file provides a mean spectrum and a
reconstruction operator; the local scores and per-dwell local reconstruction
operator can optionally refine the result. In outline, reconstruction is
``mean_spectrum + R_global @ global_scores + R_local @ local_scores``. The
guide notes that including local PCs may retain more instrument noise, so
their use should be an explicit choice. The basis version must match the
``principal_components_version`` in the product.

Recommended Satpy representation:

* Name stored products explicitly, such as ``lwir_global_pc_scores`` and
  ``mwir_local_pc_scores``. Keep the PC axis named ``global_pc`` or
  ``local_pc``; it is not a spectral channel axis and should not be called
  ``bands`` or assigned wavenumbers.
* Preserve the packed-value decoding (scale and offset) performed by the
  NetCDF reader, and retain quality/overflow flags. Identify these datasets as
  PC scores, not radiances.
* Only expose radiance or brightness temperature when a defined conversion,
  spectral response treatment, units, and validation are implemented.
  Equivalent brightness temperature derived from a reconstructed spectrum is
  not the same product as a measured imager band.

One possible Satpy ``calibration`` DataID scheme is ``pc_score``, ``radiance``,
and ``brightness_temperature``. ``pc_score`` is technically a data
representation rather than a radiometric calibration, but using the key can
make the available forms explicit to ``DataQuery`` and composite
prerequisites. Keep global and local score products distinct by name (they are
different arrays, not alternate calibrations of one array). If future L1B
full spectral-sample (SSS) files are supported, their effective radiances
should be distinct from PC scores. Reconstructed radiance and derived
brightness temperature should likewise be explicit, documented products.
Only advertise calibration values in YAML that the reader can actually
produce.

Where should reconstruction live?
---------------------------------

Reconstruction is optional, needs an external basis file, combines global and
optionally local score arrays, and creates a new spectral product. It should
not happen implicitly in ``get_dataset``. A small, separately tested
reconstruction function should own the numerical operation and basis-version
checks. If exposed through Satpy, a configured derived product/compositor or
an explicit reader option is a better fit than pretending the score array is
already radiance. A conventional single-input modifier is a poor fit when the
operation needs two score arrays plus external basis data; modifiers are more
appropriate for a correction of one already meaningful dataset.

The support file is not itself a geolocated image dataset. Its coefficients
and spectral grid can be attached as coordinates or metadata to a derived
spectrum where appropriate. Do not create synthetic imagery or pretend
metadata are observation datasets merely to make them discoverable. Conversely,
an algorithmically derived radiance spectrum is a legitimate derived dataset
if its dependencies, units, calibration, support-file version, and
computational cost are made explicit. Auxiliary data handling should follow
Satpy's auxiliary-data cache conventions rather than bundling a potentially
versioned basis into the reader.

PC support-file integration
---------------------------

The supplied ``RSP_OPE_BASEEV_MTS1+IRS_20260420121402_V3.h5`` support file is
about 20 MB and contains, for each of LWIR and MWIR, a 150 x Nwavenumber
``reconstruction_operator`` and an Nwavenumber ``mean_spectrum``. The
associated ``eigenvectors`` and ``noise_normalisation`` are useful for other
operations, but reconstruction from the published operator does not need to
load the 877 x 877 / 1076 x 1076 normalization arrays. The example PC product
reports its basis identity in
``/state/processor/principal_components_version``. Its per-band
``global_pc_file`` is another processor-file reference; it should not be
assumed to be a directly usable URL or a complete basis-version mapping.

Recommended user experience: retrieve the exact basis **on demand** only when
a derived radiance/brightness-temperature product is requested, and cache it
using Satpy's existing ``DataDownloadMixin`` / ``satpy.aux_download`` and
configured ``data_dir``. Ordinary PC-score loading must not trigger a network
request. Respect Satpy's ``download_aux`` setting: with downloads disabled,
use an explicitly configured/local basis or raise an actionable error that
names the required version and expected cache location. Support offline
prefetch through Satpy's existing auxiliary-data retrieval tooling.

The lookup must be version-specific: use the product's
``principal_components_version`` to select an immutable URL, filename, and
verified checksum. Never silently use the newest basis or a merely
same-shaped file; that can produce plausible but scientifically incorrect
radiances. Preserve a user override/local-file option for restricted access,
new commissioning versions, mirrors, and operational deployments. If the
EUMETSAT download is not available at a stable unauthenticated URL, leave
download optional and require the user to supply the file rather than
embedding credentials or adding an undocumented network path.

Basis loading should remain lazy with respect to image data. The small
operator and mean spectrum may be loaded/cached as numpy arrays, while PC
scores stay dask-backed; apply the matrix operation by spatial chunks and do
not load or compute a whole dwell's reconstructed spectral cube just to
retrieve one selected channel. Test operator orientation against the EUMETSAT
MATLAB example and a known reconstruction. Test cache/version selection,
missing-basis errors, offline mode, checksum mismatch, and that PC-only loads
perform no download.

IRS channels for composites
---------------------------

Satpy composite prerequisites resolve datasets through their ``DataID`` and
YAML metadata; a composite cannot conveniently ask the reader to index an
arbitrary wavenumber from an otherwise opaque PC-score vector. A reusable set
of spectral channels therefore needs an explicit reader/compositor interface,
not just a full-spectrum DataArray with a ``wavenumber`` coordinate.

For an airmass-style composite, derived IRS channels should be brightness
temperatures: the conventional recipe uses brightness-temperature differences
and brightness temperatures from water-vapour and infrared channels. Satpy
dataset identifiers should make the actual quantity queryable, for example
``calibration: brightness_temperature`` versus ``calibration: radiance``.

Recommended progression for spectral recipes such as airmass:

1. Keep the stored PC-score DataArrays separately loadable and nameable.
2. Implement and validate lazy reconstruction of the spectral radiance using
   the matching global basis and the optional local-PC term. Preserve the
   wavenumber axis and radiance units.
3. Define a small, explicit channel extraction / bandpass operation that
   turns the reconstructed spectrum into named channel DataArrays. Specify
   whether each channel is a sample at a wavenumber or an integral over a
   response function; for comparison to imager products, a response-function
   integral is generally more meaningful than an arbitrary single spectral
   sample. Record channel bounds or response identity in metadata.
4. Expose the resulting channels through dataset IDs that Satpy composite
   prerequisites can query (for example a channel name/wavelength with a
   radiance or brightness-temperature calibration). Then define an IRS
   composite YAML with explicit channel dependencies and normal Satpy
   enhancement configuration.

This keeps arbitrary spectral selection out of the basic NetCDF handler and
avoids registering thousands of DataIDs for individual spectral samples. A
channel extractor could be a dedicated compositor with parameters for the
requested response, or a deliberately small set of derived reader datasets
for the standard channels used by supported composites. Choose after
confirming how PC reconstruction is versioned. **Decision:** synthetic IRS
channels for composites should integrate over explicit response functions;
they should not silently fall back to a nearest spectral sample. The supplied
``IRS_SRF.nc`` contains the IRS instrument line shape on a 1 m-1 offset grid
for LWIR and MWIR. It is normalized to unit area and has negative sidelobes;
it characterizes the instrument's light-apodized spectral samples, not the
separate broad channel response curves for an imager-style airmass RGB. Since
the L1B spectra have already undergone light apodization, do not apply the IRS
line shape a second time during channel extraction. The target response
curves (or documented experiment-specific response definitions) still need to
be identified for channel integration.
Brightness-temperature conversion should be applied to spectrally appropriate
radiance, with assumptions and units documented.

Calibration levels and own reader datasets
------------------------------------------

The sample L1B files are **PC products**, not uncompressed SSS radiance
products. The first implementation should therefore expose only actual
variables in each file (including useful quality and geometry variables) and
keep stored PC scores distinct from derived radiances. The L2 SVP product is
also exposed as the variables it contains; it is not an L1 calibration level.

There are reasonable reader-generated additions, but they should be limited
and identifiable:

* Normalize dimension names and attach coordinates that exist in the file
  (for example latitude/longitude and the L2 pressure vector).
* Provide an optional derived spectrum only when the matching PC basis is
  available and validated.
* Do not fabricate brightness temperature, spectral channels, or spatial grids
  when the input does not support them.

For variable-length/static axes that are needed to interpret a dataset,
prefer xarray coordinates (or clear metadata) over loading them as if they
were ordinary two-dimensional Satpy image datasets. Preserve quality flag
values and meanings as metadata; do not silently convert categorical flags to
floating-point geophysical fields.

Dwells, overlap, and time
------------------------

An IRS L1B BODY chunk corresponds to an Earth-view dwell. A dwell is a
stop-and-stare acquisition of roughly 9.7 seconds and contains 160 x 160
spatial samples per spectral band. There is no simultaneous full-disc scan:
assembling a LAC or repeat cycle combines observations acquired at different
times. The nominal scan advances to adjacent dwell areas, and the sounding
locations move as the satellite orbit oscillates; the L1 products do not
spatially resample them. The format also includes dummy Sun-avoidance chunks
with no science measurements. ``dwell_type``, ``dwell_number``, sensing times,
geolocation, and quality flags must therefore remain available when users
combine dwells.

Do not conflate several different meanings of overlap:

* Adjacent dwells are expected to overlap at their borders. The L1 ATBD
  describes a coverage table listing up to two already-covered adjacent
  dwells and the corresponding overlapping corners; it checks for a nearby
  sample center (half-pixel threshold, still marked TBC in that ATBD) and a
  minimum overlap of four pixels from the border. This makes overlap a
  deliberate coverage property, not necessarily duplicate sampling. IRS also
  has wavelength-dependent spatial response, and detector sampling varies
  from about 4 km at nadir to over 10 km near the limb. A nearest-center
  duplicate rule can discard useful information.
* Orbit motion shifts pixel geolocations from day to day, which may be useful
  for super-resolution studies. Snapping all dwells to one fixed grid during
  reading would discard this information.
* The L2 PWLR algorithm itself uses overlapping 4 x 4 retrieval boxes shifted
  by two pixels. Its specification says the output for each IRS pixel combines
  the retrievals that include that pixel (four in the interior and fewer at
  edges). This is internal algorithm processing, not a generic instruction to
  mosaic separate L2 files. The L2 product's own latitude/longitude and time
  metadata should determine its output geometry.

The safe default is to preserve a dwell as an independent observation and
never silently average, drop, or prioritize overlapping samples. For
multi-dwell workflows, support a collection of scenes/frames (for example via
``MultiScene``) or an explicit mosaic operation, rather than making a single
reader file handler choose a winner. If a user requests a mosaic, expose an
explicit policy: keep all observations, nearest footprint/center, quality
flag filtering, best-quality selection, time priority, or a documented
weighted aggregation. Retain provenance and the selected/combined dwell
information where feasible. Invalid geolocation and Sun-avoidance dummy
chunks must be treated as missing, not as valid zero-valued data.

SwathDefinition or AreaDefinition?
----------------------------------

Use a ``SwathDefinition`` for native L1B dwell data: the product supplies
two-dimensional per-sample latitude and longitude, and the locations vary
with the orbit. The reader should not infer a regular projection merely
because the array has a rectangular shape. The single supplied coordinate
pair is for LWIR; the guide reports a small residual MWIR/LWIR alignment
difference (up to about 1.2 km at nadir), so it is an approximation for MWIR
and should be documented rather than silently described as exact band
geolocation.

Use a ``SwathDefinition`` for L2 products when their per-pixel latitude and
longitude define the cells. Use an ``AreaDefinition`` only after a user has
selected a regular target grid and performed explicit resampling, or when a
product specification explicitly defines a regular projected grid. Native
L2 array dimensions such as ``Nlat`` and ``Nlon`` alone do not establish that
the product is an AreaDefinition.

The 480 x 480 DC image variables are out of scope for the first reader
version. Future support would require validating the row/column registration
(including the relationship between each 3 x 3 detector block and the 160 x
160 spatial sample), orientation, edge handling, and accuracy of an
interpolated 480 x 480 geolocation. ``pytroll-geotiepoints`` may be useful to
densify the supplied navigation, but it only interpolates known tiepoints; it
does not itself establish sub-pixel viewing geometry. A matching
480 x 480 ``SwathDefinition`` must exist before standard Satpy resamplers can
process these images.

Should there be an IRS-specific resampler?
------------------------------------------

For one dwell at a time, Satpy's existing resamplers should be used once its
native SwathDefinition is available. However, an **optional IRS-specific
multi-dwell mosaic/resampling component is likely needed** for overlap-aware
assembly. Generic resamplers operate on a source geometry and do not
understand IRS dwell adjacency/overlap tables, dwell types, sensing times, or
the product quality flags. Those are exactly the criteria users may need to
control when several dwell swaths contribute to one target pixel.

This component need not invent a new nearest-neighbor kernel. It may orchestrate
existing Pyresample primitives while handling multiple dwell swaths together,
applying IRS-specific candidate selection/aggregation, and then producing a
user-selected target AreaDefinition. Keep this as an explicit operation, not
hidden in file reading. Expose policies such as retaining all samples,
quality-screened selection, time priority, or a documented weighted
aggregation; do not silently choose a winner or average overlapping
measurements. The target grid, quality flags, time window, and whether
selection uses pixel centers or footprints should be user controlled. L2
products need their own policy: the PWLR overlap has already been resolved by
the L2 processor and should not be treated as duplicate L1 dwell samples.

Keep high-resolution DC-image navigation interpolation separate from this
multi-dwell component: the former creates a matching per-pixel swath from
sparse geolocation; the latter combines multiple already-geolocated dwell
swaths. Tests should cover adjacent and overlapping dwells, quality/time
selection, seams, invalid geolocation, missing/dummy dwells, and lazy dask
computation. A footprint-aware aggregation should be preferred where the
scientific use requires accounting for IRS' wavelength-dependent point-spread
function rather than treating centers as exact point observations.

Further development questions
-----------------------------

* Confirm how Satpy's multi-file reader represents multiple files with the
  same dataset name and distinct sensing times, and design the IRS mosaic API
  to retain each contributing dwell and its provenance.
* Add a reader integration test with representative BODY files, including a
  dummy Sun-avoidance file; verify detector-resolution variables remain
  unavailable until their geolocation support is implemented.
* Add tests for the actual auxiliary PC basis version and reconstruction
  results before advertising derived radiances or brightness temperatures.
* Keep calibration conventions, platform naming, L2 variable metadata, and
  file-pattern coverage aligned with the current EUMETSAT product baseline.
