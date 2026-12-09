=====================================
MTG IRS reader: data model and design
=====================================

.. _irs_l1_user_guide: https://user.eumetsat.int/resources/user-guides/mtg-irs-level-1-data-guide
.. _irs_l0_l1_format_spec: https://user.eumetsat.int/s3/ope-eup-strapi-media/MTG_IRS_Level_0_and_1_Format_Specification_IRSL_1_FS_aaca9b60ca.pdf
.. _irs_l1_atbd: https://user.eumetsat.int/s3/eup-strapi-media/MTG_IRS_Level_1_Algorithm_Theoretical_Basis_Document_v2_7b42d5efaa.pdf
.. _irs_l2_processing_spec: https://user.eumetsat.int/s3/ope-eup-strapi-media/MTG_IRS_Level_2_Processing_Specification_fbadac6c40.pdf

This note records design decisions and open questions for the MTG Infrared
Sounder (IRS) readers. It is intended to be read alongside the EUMETSAT
`MTG IRS Level 1 data guide <irs_l1_user_guide_>`_, the
`Level 0/1 Format Specification <irs_l0_l1_format_spec_>`_, the
`Level 1 Algorithm Theoretical Basis Document <irs_l1_atbd_>`_, the
`Level 2 Processing Specification <irs_l2_processing_spec_>`_, and the Level 2
release note supplied with the sample data (a MAG document that is not
publicly available). Product versions and configurations evolve; the files
themselves remain the authority for the variables they contain.

Terminology: ISO 80000-3:2019 uses **repetency** for the quantity the IRS
products and `Level 1 data guide <irs_l1_user_guide_>`_ call wavenumber. This
design document uses “repetency (wavenumber)” to introduce the ISO term
alongside common usage; literal IRS product variable and dimension names such
as ``wavenumber`` remain unchanged for compatibility.

Current reader scope
--------------------

The currently implemented ``irs_l1b_pc_nc`` reader supports the EUMETSAT
`IRS Level 1B PC product <https://user.eumetsat.int/catalogue/EO:EUM:DAT:0737>`_
only. It does not support the separate
`IRS Level 1B SSS product <https://user.eumetsat.int/catalogue/EO:EUM:DAT:0741>`_;
that product requires a distinct reader and name (for example
``irs_l1b_sss_nc``) if added later. The L1B PC reader dynamically exposes its
spatial variables and returns PC scores as stored. The L2 SVP discussion in
this note records design thoughts for a future reader, which is not yet
implemented. That future reader would retain non-spatial dimensions
(for example pressure level, cloud layer, or emissivity repetency
(wavenumber)) and attach the root L2 pressure vector to profile arrays as a
coordinate. Spatial arrays are lazy and use ``y`` and ``x`` for their spatial
dimensions.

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
the instrument's spectral measurements. They must be reconstructed with the
matching basis before being represented as spectral radiances.
For the global scores, the support file provides a mean spectrum and a
reconstruction operator; the local scores and per-dwell local reconstruction
operator can optionally refine the result. In outline, reconstruction is
``mean_spectrum + R_global @ global_scores + R_local @ local_scores``. The
`Level 1 data guide <irs_l1_user_guide_>`_ notes that including local PCs may
retain more instrument noise, so their use should be an explicit choice. The basis version must match the
``principal_components_version`` in the product.

Recommended Satpy representation:

* Name stored products explicitly, such as ``lwir_global_pc_scores`` and
  ``mwir_local_pc_scores``. Keep the PC axis named ``global_pc`` or
  ``local_pc``; it is not a spectral channel axis and should not be called
  ``bands`` or assigned repetency coordinates.
* Preserve the packed-value decoding (scale and offset) performed by the
  NetCDF reader, and retain quality/overflow flags. Identify these datasets as
  PC scores, not radiances.
* Only expose radiance or brightness temperature when a defined conversion,
  spectral response treatment, units, and validation are implemented.
  Equivalent brightness temperature derived from a reconstructed spectrum is
  not the same product as a measured imager band.

Do not use ``calibration: pc_score`` to identify the stored PC vectors as an
alternate calibration of radiance: the score array and reconstructed spectrum
have different dimensions and are different representations. Keep global and
local score arrays as distinctly named source datasets. For a derived channel
with the same spatial and channel dimensions, Satpy's ``calibration`` DataID
key may distinguish supported ``radiance`` and
``brightness_temperature`` representations. Only advertise those values when
the reader/compositor can produce them with defined units and a validated
conversion.

Where should reconstruction live?
---------------------------------

Reconstruction is optional, needs an external basis file, combines the global
score vector with the optional local-score correction, and creates derived
radiances. It should not happen implicitly in ``get_dataset``. Keep a small,
separately tested numerical function for the reconstruction/projection and
basis-version checks, and expose requested products through a configured
custom compositor. A user should be able to request a supported derived
channel with ``Scene.load`` just like any other Satpy dataset; its compositor
dependencies load the relevant PC-score source arrays and the compositor
returns the geolocated channel. This keeps raw PC access simple while making
derived data discoverable through Satpy's normal dependency system. A
conventional single-input modifier is a poor fit when the operation combines
several score arrays and external basis data; modifiers remain appropriate
for corrections to one already meaningful dataset.

The support file is not itself a geolocated image dataset. Its coefficients
and spectral grid are compositor inputs, not user-facing image datasets. A
derived IRS channel is a legitimate Satpy dataset if its dependencies, units,
response definition, calibration, support-file version, and computational
cost are explicit. Auxiliary data handling should follow Satpy's
auxiliary-data cache conventions rather than bundling a potentially versioned
basis into the reader.

PC support-file integration
---------------------------

EUMETSAT provides the
`PC basis ZIP file <https://user.eumetsat.int/s3/ope-eup-strapi-media/RSP_OPE_BASEEV_MTS_1_IRS_20260420121402_V3_f3679c5dc8.zip>`_,
which contains ``RSP_OPE_BASEEV_MTS1+IRS_20260420121402_V3.h5`` (about 20 MB).
It contains, for each of LWIR and MWIR, a 150 x N-sample
``reconstruction_operator`` and an N-sample ``mean_spectrum`` on the repetency
(wavenumber) grid. The associated ``eigenvectors`` and ``noise_normalisation``
are useful for other operations, but reconstruction from the published
operator does not need to load the 877 x 877 / 1076 x 1076 normalization
arrays. The example PC product reports its basis identity in
``/state/processor/principal_components_version``. Its per-band
``global_pc_file`` is another processor-file reference; it should not be
assumed to be a directly usable URL or a complete basis-version mapping.

Recommended user experience: retrieve the exact basis **on demand** only when
a derived radiance/brightness-temperature compositor is requested, and cache
it using Satpy's existing ``DataDownloadMixin`` / ``satpy.aux_download`` and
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
new commissioning versions, mirrors, and operational deployments. The current
version-specific EUMETSAT URL is stable; the IRS team expects a new basis and
URL in spring 2027 for newer data.

**TODO:** implement a source-controlled registry mapping each supported
``principal_components_version`` to its EUMETSAT URI, cache filename, and
verified checksum. Add the spring 2027 version as a separate entry when
released. Unknown versions must fail clearly or use an explicit user override,
never fall back silently to another version.

Basis loading should remain lazy with respect to image data. The small
operator and mean spectrum may be loaded/cached as NumPy arrays, while PC
scores stay dask-backed. Do not call ``.compute()`` or ``.persist()`` on the
full score or reconstructed-spectrum arrays in the compositor. Test operator
orientation and matrix dimensions with small NumPy fixtures whose expected
results can be calculated directly. For end-to-end scientific validation,
prefer comparing a reconstructed PC product with a matching L1B SSS product
from the EUMETSAT Data Store over the same dwell, band, spectral grid, and
processing/basis version. Compare only valid samples and account for whether
the local-PC correction is included and for expected PC truncation error.
The reconstruction is not necessarily bit-identical to the SSS radiances. The
comparison can be an optional integration/reference test if the data are too
large or restricted for CI. Also test cache/version selection, missing-basis
errors, offline mode, checksum mismatch, and that PC-only loads perform no
download.

Avoid recomputing shared PC inputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The on-disk global and local PC scores are already calculated by the L1
processor; Satpy should read them once as lazy source DataArrays, not reconstruct
or cache duplicate PC-score arrays per output channel. Multiple channel
compositors loaded into one ``Scene`` should depend on the same source dataset
IDs and reuse their Dask arrays. Dask can then share common upstream read and
calculation tasks when those outputs are computed together (for example,
through one ``save_datasets`` call). It does not guarantee a persistent
in-memory result across separate computations; implicit persistence of a full
reconstructed spectrum would be risky because a 160 x 160 x 1953 float32 cube
is about 200 MB per dwell, before temporaries.

Cache the much smaller, versioned PC basis and any derived projections as
ordinary auxiliary/compositor state, keyed by basis version and band. If a
composite needs selected native repetency samples or weighted components,
linearity allows it to calculate those internally:
``q @ mean_spectrum + (q @ R_global) @ global_scores`` plus the corresponding
local-PC term. These are composite calculations, not separate reader datasets.
If several RGB components are produced together, their compositor should
reuse the cached basis/projection coefficients and the same lazy PC-score
arrays. Provide an explicit opt-in persistence path only if benchmarks show
it helps repeated, separate computations and the user accepts the memory
cost; do not silently persist the full cube.

Reconstructed spectra and composites
------------------------------------

Users should be able to request reconstructed spectral radiance and
brightness-temperature datasets through ``Scene.load``. These are full
spectral datasets on the native repetency grid, not one reader dataset per
synthetic channel. Keep the stored PC scores as separately named source
datasets; they are not radiance or alternate calibrations of an array with a
different shape. Radiance and brightness temperature may be represented as
calibration variants of the same reconstructed spectral dataset if their
dimensions and repetency coordinates match.

Reconstruction itself is a multi-input transformation (global scores, optional
local scores, local operator, and the version-matched global basis), so a
configured custom compositor is a suitable Satpy entry point. It can produce
the full spectral cube once as a Dask-backed output. Downstream composite
implementations can select the required native repetency samples from that
spectrum for as many RGB components as needed; no intermediate per-channel
datasets are required. Emulating an imager such as FCI by convolving the IRS
spectrum with FCI channel SRFs is a separate feature and is out of scope for
this reader work.

One implementation detail needs resolving: the global basis is an external
auxiliary file, but ``local_pcr_operator`` is a non-spatial matrix stored in
each L1B PC file. The current reader exposes spatial variables, not this
operator. Do not attach this matrix as a large/unhashable score-array
attribute or give it fake geolocation. Either provide an explicit internal
reader/compositor support-data path for it, or expose it as a named
non-spatial dependency that the custom compositor can request. Prototype that
dependency flow with ``Scene.load`` before committing to the compositor
architecture. Global-only reconstruction could be a useful first derived
product if local-PC support needs more work, but it must be labelled as such;
the local-PC contribution is optional in the
`product guide <irs_l1_user_guide_>`_ and may improve fidelity at the cost of
retaining additional noise.

The EUMETSAT-provided
`IRS spectral response function <https://user.eumetsat.int/s3/ope-eup-strapi-media/IRS_SRF_72c45758dd.zip>`_
is not needed to read PC scores or reconstruct the L1B radiance spectrum: the
published radiances are already light-apodized, so this instrument line shape
must not be applied a second time. It is relevant only if/when Satpy implements
a response-aware brightness-temperature conversion from the reconstructed
radiances; that conversion's assumptions and units will need validation. It
does not provide FCI channel responses and is not needed for general Satpy
composites that select native IRS spectral samples.

Calibration levels and own reader datasets
------------------------------------------

The reader handles the **PC product** (EO:EUM:DAT:0737), not the uncompressed
SSS radiance product (EO:EUM:DAT:0741). The first implementation should expose only actual
variables in each file (including useful quality and geometry variables) and
keep stored PC scores distinct from derived radiances. The L2 SVP product is
also exposed as the variables it contains; it is not an L1 calibration level.

There are reasonable reader-generated additions, but they should be limited
and identifiable:

* Normalize dimension names and attach coordinates that exist in the file
  (for example latitude/longitude and the L2 pressure vector).
* Provide reconstructed spectral radiance and brightness-temperature datasets
  through a configured compositor only when the matching PC basis is available
  and validated.
* Do not fabricate brightness temperature or spatial grids when the input
  does not support them.

The supplied files do not use NetCDF variable-length array dimensions. They
contain fixed-length auxiliary dimensions whose lengths can depend on product
or spectral band: for example, L1 ``global_pc``, ``local_pc``, and
``wavenumber`` (877 LWIR or 1076 MWIR samples), and L2 ``plev`` (101 levels),
``Nlay``, and ``wn_Emiss``. Attach real one-dimensional coordinate variables
to the relevant DataArrays where available (for example L2 ``plev`` and the
spectral grids); dimensions such as ``global_pc`` without a coordinate
variable can remain indexed dimensions. Do not expose coefficient vectors or
operators as if they were ordinary two-dimensional geolocated images. Preserve
quality flag values and meanings as metadata; do not silently convert
categorical flags to floating-point geophysical fields.

Dwells, overlap, and time
-------------------------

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

* Adjacent dwells are expected to overlap at their borders. The
  `L1 Algorithm Theoretical Basis Document <irs_l1_atbd_>`_
  describes a coverage table listing up to two already-covered adjacent
  dwells and the corresponding overlapping corners; it checks for a nearby
  sample center (half-pixel threshold, still marked TBC in that document) and a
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

Multiple BODY files can be loaded into one ``Scene``. Satpy's YAML reader
concatenates matching two-dimensional datasets along ``y``; loading the
longitude and latitude dependencies the same way produces one combined
``SwathDefinition``. ``MultiScene`` is therefore not needed just to represent
multiple dwells. A separate, explicit aggregation/mosaic operation can consume
that combined swath, or retain dwell boundaries internally if needed. Never
silently average, drop, or prioritize overlapping samples. If a user requests
a mosaic, expose an explicit policy: keep all observations, nearest
footprint/center, quality-flag filtering, best-quality selection, time
priority, or a documented weighted aggregation. Preserve provenance and
selected/combined dwell information. The standard multi-file reader currently
sets ``start_time``/``end_time`` to the overall time envelope; per-dwell time
and type are scalar in the source files and need an explicit per-dwell
representation if an aggregation policy uses them. Invalid geolocation and
Sun-avoidance dummy chunks must be treated as missing, not as valid zeros.

SwathDefinition or AreaDefinition?
----------------------------------

Use a ``SwathDefinition`` for native L1B dwell data: the product supplies
two-dimensional per-sample latitude and longitude, and the locations vary
with the orbit. The reader should not infer a regular projection merely
because the array has a rectangular shape. The single supplied coordinate
pair is for LWIR; the `Level 1 data guide <irs_l1_user_guide_>`_ reports a
small residual MWIR/LWIR alignment difference (up to about 1.2 km at nadir),
so it is an approximation for MWIR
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

For one supported 160 x 160 dwell, the reader already builds a native
``SwathDefinition`` from the file's longitude and latitude. Satpy's existing
resamplers can remap this swath to a user-selected target ``AreaDefinition``.
However, an **optional IRS-specific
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

Open design questions
---------------------

* When several BODY files are loaded in one ``Scene``, how should the reader
  preserve each dwell's identity, time, type, and provenance alongside the
  concatenated swath coordinates?
* Which overlap policies should an optional IRS multi-dwell aggregation expose
  (quality filtering, time priority, footprint-aware weighting), and should
  its default preserve all observations rather than choose or average them?
* How should the compositor obtain the per-file, non-spatial
  ``local_pcr_operator`` without presenting it as a geolocated dataset?
* Is global-only PC reconstruction sufficient for an initial radiance/
  brightness-temperature product, or must the local-PC correction be supported
  from the outset?
* What level of integration test data can be shared to validate PC
  reconstruction against matching L1B SSS radiances?
