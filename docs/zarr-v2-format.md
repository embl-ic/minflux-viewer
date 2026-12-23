# MINFLUX Viewer Zarr v2 dataset format

**Status:** adopted as the MINFLUX Viewer application format. The separate
OME-NGFF / Zarr v3 export (`core/ome_zarr.py`) is the forward-looking,
interoperability-facing format and evolves independently of this one.\
**Schema:** `1.0.0`\
**Physical storage:** Zarr v2 directory store\
**Format ids:** `org.minflux-viewer.dataset` (single dataset) and
`org.minflux-viewer.project` (multi-dataset acquisition/overlay)

This document supersedes the ZIP64/`.mfv` implementation direction in
`file_format_plan.md`. There is no previously saved MINFLUX Viewer project data to
migrate, so the former unmarked flat-column Zarr export is not a compatibility
target. The first supported application format is a marked, self-contained Zarr v2
store.

## Goals

- Preserve canonical raw localizations, including every iteration and both DCR
  columns.
- Preserve MBM points, bead names/selection, the MBM search grid and their native
  metadata without retaining a duplicate `mfxdta.zarr` store.
- Keep raw acquisition facts, derived results and viewer/process state separate.
- Reopen a saved dataset without the original `.msr` or a metadata sidecar.
- Preserve a sequential multi-channel acquisition as one reopenable overlay,
  including channel order, LUTs and per-channel transforms.
- Preserve viewer ROI geometry as well as its cached selection masks, and keep
  DID-linked image series inside the dataset that owns them.
- Remain readable with ordinary Zarr v2 tooling: arrays are ordinary NumPy/Zarr
  arrays and attributes are JSON-compatible; no pickle or object arrays are used.

## Identity and versioning

The root `.zattrs` contains:

```json
{
  "_minflux_viewer_format": "org.minflux-viewer.dataset",
  "_minflux_viewer_schema_version": "1.0.0",
  "_minflux_viewer_created": "<ISO-8601 timestamp>",
  "_minflux_viewer_app_version": "<application version>",
  "_minflux_viewer_raw_sha256": "<canonical raw fingerprint>"
}
```

The schema version and physical Zarr version are independent. Unknown schema major
versions fail explicitly. Unmarked flat-column and Imspector stores are not guessed
as application save files.

The format ID names the application; the app version identifies the writer build.
The creation timestamp includes its timezone and is separate from the original
acquisition dates retained in the native metadata. Processing-only updates keep
the original store creation metadata.

Schema 1.x excludes a fixed set of application attributes from raw fingerprints.
Adding a new root attribute, even with the application prefix, can therefore
change the fingerprint computed by an older reader.

A project root uses `org.minflux-viewer.project` with its own 1.x logical schema.
Each child below `datasets/` is still a complete marked
`org.minflux-viewer.dataset` store, so dataset boundaries remain explicit.
The fingerprint is stored on dataset roots, not the project root; pre-fingerprint
stores are compared by loading and hashing their canonical raw components once.

## Store tree

```text
dataset.zarr/
├── .zgroup / .zattrs
├── mfx/
│   ├── .zattrs                 native MFX attrs + component/layout metadata
│   ├── loc_x, loc_y, loc_z     metres; canonical raw coordinates
│   ├── dcr_0, dcr_1            both native DCR channels
│   ├── itr, vld, tid, tim, ... all other canonical raw columns
│   └── ...
├── grd/
│   ├── mbm/
│   │   ├── .zattrs             native MBM attrs and `used`
│   │   └── points              structured native MBM point array
│   └── search_0/
│       ├── .zattrs             native search-grid attrs
│       └── points              structured native search point array
└── viewer/
    ├── dataset/                file/calibration/channel description
    ├── metadata/               acquisition/app provenance
    ├── state/                  filters, transforms and persistent view state
    ├── rois/                   portable viewer ROI geometry (when present)
    ├── images/                 embedded-image manifest (when present)
    ├── derived/                computed arrays
    └── derived_last/           last-valid derived arrays, when required
```

Native acquisition root attributes such as `rois` and `version` remain directly on
the root. Native MFX attributes such as `did`, `acquisition_date`, `measurement` and
`scan_range` remain directly on `mfx`. This makes the relationship with the vendor
store visible while reserved `_minflux_viewer_*` keys identify the extension.

Acquisition dates are restored from the native MFX record as well as viewer
metadata. On MSR import, the recorded used-bead list may come from the vendor's
top-level `mbm` controls or its older `grd/mbm` location; the saved store carries
the effective list on `grd/mbm`. An explicitly empty list remains empty. A list
omitted by an older exporter cannot be reconstructed without the source MSR.

## Data rules

### Raw MFX

`mfx` uses one Zarr array per field. Vector fields are split into columns:

- `loc` → `loc_x`, `loc_y`, `loc_z`
- `dcr` → `dcr_0`, `dcr_1`
- other supported spatial vector fields use the same `_x/_y/_z` convention

Columns are recomposed into a canonical flat m2410 structured array during load and
then pass through the normal loader. Raw coordinates remain in metres and Z scaling factor is a
view/calibration value, so Z is not corrected twice.

### MBM and search grid

The structured point arrays remain structured arrays because they are small and this
retains the native relationship among `gri`, `xyz`, `tim` and `str`. Bead naming
(`points_by_gri`) and the used-bead list remain attached to the MBM component.

### Processing state

`viewer/metadata` and `viewer/state` are recursive JSON-compatible payloads. NumPy
arrays are stored below their payload's `arrays/` group and referenced from the JSON
tree. `viewer/derived` uses named ordinary arrays. On reload, a derived array aligned
to materialized localization rows is restored both to `dataset.derived` and the
materialized attribute table.

Active filters have one canonical persistent location:
`viewer/state` → `filter_specs`. Each ordered specification records
`attribute`, aggregation `mode`, iteration selector `itr`, numeric `lo`/`hi`,
and `lo_inc`/`hi_inc`. The accompanying `filter_mask` is a cached result stored
as a payload array, not the filter definition. On load the mask is available
immediately, the specifications are re-evaluated after derived attributes are
ready, and opening the Filter dialog reconstructs the enabled rows with their
saved modes, iterations, bounds and inclusivity. Keeping this in `viewer/state`
instead of duplicating it under another node follows the one-fact/one-location
rule and lets stores written before dialog reconstruction was fixed reopen
without migration.

### Multi-dataset project, images and ROIs

An overlay/acquisition is stored as:

```text
acquisition.zarr/
├── viewer/
│   ├── project/                 member/order/overlay manifest
│   ├── rois/                    geometry + owning dataset id
│   └── images/                  image path/DID/owner manifest
├── datasets/
│   ├── d000000/                 complete dataset store
│   │   └── images/*.tif         DID-linked calibrated OME-TIFFs
│   ├── d000001/
│   │   └── images/*.tif
│   └── d000002/
│       └── images/*.tif
└── images/unassigned/*.tif      selected images with no source DID
```

OME-TIFF is deliberately used for embedded images: it retains the existing image
calibration/metadata round trip and is a normal file inside the directory store.
Zarr places no restriction on such additional payload files. The project manifest,
not folder-name guessing, is authoritative for association. Images carrying the
vendor `source_did` go below their owning dataset; an image with no DID remains
explicitly unassigned rather than being attached to an arbitrary channel.

Acquisition ROIs from the native store remain native root attributes on their
dataset. Viewer-created ROIs are a different object and live under `viewer/rois`.
Their cached masks remain derived/state arrays; their geometry record is stored once
and is reattached to the session ROI store with the new dataset index on load.

## Write behavior

- Zarr saves are raw-canonical plus separate processing state; a baked-only snapshot
  is rejected.
- No sibling `_metadata.json` is written.
- The former `_mfx.zarr + _mbm.zarr + _mfxdta.zarr` MSR export is retired. A
  multi-dataset MSR export writes one `<msr-name>.zarr` project; a single selected
  dataset remains a single dataset store.
- File > Save As automatically expands the active dataset to every member of its
  overlay. Its live transform, order and LUT are saved per channel. DID-linked MSR
  images are embedded automatically.
- A complete replacement is transactional at directory level: write and validate a
  same-filesystem temporary store, move an existing target aside to a hidden
  `.<name>.backup-<id>` beside it, install the new store, then remove the backup. A
  failed replacement restores the previous store.
- A save moves or removes nothing it cannot show to be its own. Before anything
  moves, the save records the directory: its own file-system identity, the identity
  of each entry directly inside it, and the type, size and modification time of
  every entry below it. Links and junctions are recorded, never followed. A
  directory moves only while it still matches its record. If another program
  replaced or changed the store, or created something at a name that was free, the
  save is refused and that object is left in place. After each move the result is
  checked again. If a different object stands at the new name in the instant after
  the save's own move, it is left where it is and the error says so; nothing found
  at a public name is ever moved into a folder that is about to be removed. A
  previous store is restored only while it still matches its record; a missing or
  changed backup is reported rather than restored.
- Removal follows the same record. A backup, or a group being rolled back, is first
  renamed to a hidden `…discard-<id>` name, so a removal that stops part-way never
  leaves a partial copy under the old name. Only the files and folders that were
  recorded are then deleted, each checked just before. A file another program
  changed, or a folder it added to, survives and is reported. The temporary store
  is removed only while it is the directory this save created.
- A saved store or package has the access rights of the folder it is saved in. The
  temporary store is created with those rights, because a moved directory keeps the
  rights it was created with.
- Windows denies a directory move while another program, such as an indexer or
  virus scanner, briefly holds a file inside it open. That denial is retried for at
  most one second, and only while the directory still matches its record; it is
  checked again after every wait. Removal waits out such a reader in the same way.
  So does replacing an existing sealed package, which is one file, as long as the
  old and the new file both stay as they were at the first denial.
  If clean-up still cannot finish, the save's own error is kept and the leftover
  directory is reported.
- With `overwrite=False`, complete dataset/project stores and sealed packages
  refuse any destination created during the save, without backing it up or
  deleting its contents. A link or junction at the output name is also refused.
  Windows uses non-replacing rename. POSIX directory publication briefly reserves
  an empty directory before renaming the prepared store over that reservation;
  if it is populated meanwhile, publication fails and its contents remain intact.
  Extraction through `unpack_minflux_zarr` uses the same directory publication.
  This does not exclude other programs that themselves replace existing paths.
- A processing-only overwrite first recomputes SHA-256 fingerprints from the actual
  stored and in-memory canonical MFX/MBM/search components and native metadata. The
  stored digest is also checked for external raw-chunk changes. The update is refused
  if the store type, dataset count, or any raw fingerprint differs. Matching is by DID
  plus fingerprint, so changing overlay order does not swap channel ownership.
- After that verification, only the root/child `viewer/` directories are staged and
  transactionally replaced. Raw Zarr chunks and embedded OME-TIFF files remain in
  place. Existing image manifests and unknown optional viewer extensions are carried
  forward; adding/replacing an embedded image requires a complete replacement.
- A dataset store inside a project (`datasets/<id>/`) is not updated on its own:
  that would leave the project's datasets from different saves. The
  processing-only update of the whole project is used instead.
- Every save writes one id, `_minflux_viewer_generation`, to the attributes of each
  `viewer/` group it creates and of each payload group inside it (`metadata`,
  `state`, `derived`, `derived_last`, `project`, `images`, `rois`). The root and
  every member of a project share it. If a processing-only update fails, each
  installed group is moved away and each previous group returns to a free name;
  nothing another program created is removed. An update that can neither complete
  nor be undone leaves a note, `.viewer.unresolved-<id>.txt`, in the store. This
  happens when an installed group no longer matches its record, or a previous group
  cannot return. The note names every path involved. A previous group that could
  not return stays beside its place as `.viewer.backup-<id>`. The store, or for a
  project the project and each of its datasets, does not open while the note
  exists, and no save replaces anything in it: neither a processing-only update
  nor a complete replacement. Once the processing state has been recovered by
  hand, removing the note opens the store again.
- A load takes all processing groups from one save. A payload group marked with a
  save other than its `viewer/` group's, a project whose groups disagree, or a
  dataset store whose `viewer/` is missing while a backup exists can mean the
  store changed while it was being read, or that an earlier update was
  interrupted. A read also counts as disturbed when the identity or modification
  time of the store directory, of its `datasets/` directory or of a project member
  changed during it. A disturbed read is repeated after a short wait, up to four
  reads in all. A store whose groups still disagree on the last read, while
  nothing changed, is refused. The error lists each `.viewer.backup-`
  copy, whether it looks complete, and which save it and the other groups hold.
  Only a complete copy from the save the other groups belong to can take the
  place of the group beside it. The error does not promise that any copy is
  usable. Stores written before generations existed carry none and open as
  before; a payload group without an id is accepted.
- These checks compare what the file system reports. A change within one tick of
  its clock (about 16 ms on Windows) can go unnoticed by the read check, as can
  any change on a file system that keeps no directory modification time, such as
  FAT. FAT and exFAT can give a directory a new identity when it is renamed; a
  moved directory is then recognised by the identities of the entries inside it.
  A copy that reproduces every recorded identity, size and time cannot be told
  apart. A file such as `Thumbs.db` or `.DS_Store` that a file browser writes into
  a store makes it differ from its record. A save then refuses to move it and
  leaves it in place.
- Arrays use Blosc/LZ4 with byte shuffle and approximately 1 MiB row chunks.

## Current UI

Use **File > Save As > Zarr (.zarr v2) format**. The ordinary Save/Export dialog also
labels the same backend as **MINFLUX Viewer Zarr v2 (.zarr)** and pins it to raw
canonical content because processing is stored separately inside the package.
When the target already exists, the application offers **Update processing only**,
**Replace complete store**, or **Cancel**. Processing-only is the default and fails
safely rather than modifying raw data when the fingerprints do not match.
The Zarr-specific non-native path chooser treats an existing `.zarr` directory as
the package being saved: pressing **Save** returns that path instead of navigating
into the directory, after which the three-way overwrite prompt is shown.

## Acceptance coverage implemented

`tests/test_minflux_zarr.py` verifies:

- format/schema markers and group layout;
- exact raw structured-field round trip, including both non-complementary DCR
  columns;
- MBM/search points and native attributes;
- Z scaling factor, filter mask, transform, custom metadata and derived arrays;
- exact filter specifications and Filter-dialog row reconstruction on reopen;
- multi-channel project membership, transforms, embedded-image association and ROI
  geometry restoration;
- replacement cleanup/transaction behavior;
- processing-only overwrite without changing raw chunk timestamps, raw-mismatch
  refusal, unknown-viewer-extension preservation, and reordered project channels;
- accepting an existing `.zarr` directory from the save chooser without entering it;
- explicit rejection of unmarked legacy stores and baked snapshot mode;
- the File-menu entry targets the new backend.

The related save/MSR integration suites verify that the old three-store MSR export is
retired and the enriched store reopens through `core.loader.load_zarr`.

## Measured at full scale

Reference acquisition `3_BD+A_MRED_75pM_MINFLUX_3D.msr` (318 MiB `.msr`,
192,334 localizations, **20,134,823 raw iteration rows**, 26 canonical columns),
on a Windows workstation:

| operation | time | note |
|---|---|---|
| parse + load the `.msr` | 9.8 s | for comparison |
| **write the store** | **14.0 s** | 1.4 M raw rows/s |
| **read the store back** | **9.6 s** | on par with reading the `.msr` |
| **processing-only update** | **8.1 s** | 1.7x faster than a full write |
| output size | **199 MiB** | 1.6x smaller than the `.msr` |

All 26 raw columns round-trip bit-identically at this scale, and a
processing-only update leaves every raw chunk file untouched (verified by
mtime).

On a small single-channel acquisition (15,886 localizations / 1.39 M raw rows)
the store is 15.8 MiB against a 72.5 MiB `.msr` — 4.6x smaller. The compression
ratio is data-dependent; native dtypes (`float16` cfr/dcr, `uint32` counts) are
preserved rather than widened, which is where most of the saving comes from.

### Why the processing-only update costs what it does

It is dominated by two integrity hashes, not by writing: the in-memory dataset's
canonical digest (~5.7 s) and the store's own (~2.4 s). The store side is hashed
by reading its arrays directly rather than by loading a full dataset — doing the
latter cost 16.5 s and made the "fast" path *slower than replacing the whole
store*, defeating its purpose. `_store_raw_fingerprint` and
`_dataset_raw_fingerprint` therefore share one `_raw_parts`/`_raw_digest`
routine so they cannot drift; `tests/test_minflux_zarr.py` pins their equality
and pins that the direct read still detects an externally rewritten chunk.

Of the remaining in-memory cost, ~3 s is `dataset_to_mfx_array` building a
20 M-row structured array only for `flatten_mfx_array` to split it back into
columns. Removing that round trip would need a canonical-column builder that is
provably identical to the current pair; not attempted.

## Single-file packaging (`.zarr.zip`)

**Both forms are offered in File ▸ Save As** — *Zarr (.zarr v2) format* writes
the directory store, *Zarr (.zarr.zip v2) single file* writes the sealed package
(`save_processed(fmt="zarr_zip")` → `write_minflux_zarr_package`, which builds
the store in a temporary directory, validates it, packs it and renames into
place). The content is identical: raw canonical data, MBM/search, viewer state,
ROIs, overlay channels and embedded images all live inside, and neither writes a
metadata sidecar. The **only** difference is that the package cannot take a
processing-only update, so saving over one always rewrites it; the overwrite
prompt (Update / Replace / Cancel) is therefore offered for `.zarr` alone.

`pack_minflux_zarr(store)` seals a directory store into one `.zarr.zip`;
`unpack_minflux_zarr(package)` reverses it; and `load_minflux_zarr` opens a
sealed package **directly**, without unpacking. Measured on the 199 MiB / 2,004
member reference store: pack 1.1 s, open 10.0 s (vs 9.6 s for the directory
form), unpack 3.2 s, byte-identical either way, no size penalty.

Members are stored with `ZIP_STORED`, because the chunks are already
Blosc-compressed and deflating them again costs time for nothing. ZIP64 is
enabled, lifting the 4 GiB and 65,535-member limits; the reference store needs
2,004 members, so the ceiling is remote.

**The zip is a sealed distribution copy, not the working format.** A
processing-only update replaces members of `viewer/`, and a zip cannot replace a
member — writing one again *appends a second entry with the same name*. Readers
then disagree (`zipfile` and Zarr take the last, some archive tools take the
first) and the file grows on every save. So the directory store stays the
editable form, and `unpack_minflux_zarr` refuses a package containing duplicate
members rather than silently picking one.

This mirrors how Zarr v3 `ZipStore` is used, so the two formats package the same
way.

## Processing state beside untouched raw data

The self-contained store is one of two routes. The other is the **metadata
sidecar** (`<stem>_viewer_metadata.json`, `METADATA_JSON_MARKER`), which carries the
same application state *next to* a raw file this application never rewrites —
`.mat`, `.npy`, `.csv`, `.json`, `.npz` and `.msr` alike. It is deliberately
application-specific rather than format-specific: one schema, one reader, no
per-format variants. It records acquisition provenance, gating, calibration
(Z scaling factor + provenance), the overlay transform, `filter_specs`, and **ROI records**
in the same JSON shape the Zarr v2 store and the OME-Zarr v3 package use, so a
ROI means the same thing wherever it is written. `apply_metadata_recipe`
restores all of it, putting ROIs on `metadata["minflux_viewer_roi_records"]` —
the same key the Zarr loader uses.

New sidecars include `generated_by` with `name: "minflux-viewer"`, the application
`version`, and a timezone-aware ISO-8601 `created` timestamp. The universal
`<stem>_viewer_metadata.json` can accompany
equivalent MAT, NPY, JSON and CSV exports. Producer information does not affect
whether their processing recipes are compatible. MAT exports also identify the
application and version in their descriptive file header; their measurement
variables and the NPY, JSON and CSV data layouts remain unchanged.
Reusing a preserved sidecar retains its original producer version and date,
including when another format is exported later. Rewriting it records the latest
writer and metadata creation time.

## Images

Images live **inside the store** as OME-TIFF files, written by
`_export_embedded_images`: `datasets/<id>/images/<name>.tif` for a series whose
`source_did` matches that dataset, `images/unassigned/<name>.tif` for the rest
(confocal channels, overviews — these carry no DID). `viewer/images` holds the
manifest. Zarr ignores keys that are not `.zgroup`/`.zarray`/chunks, so a plain
`zarr.open()` on the store is unaffected; verified on a 33-image store where the
TIFFs are 31.6 MiB of 65.9 MiB.

**The store is self-sufficient and must never consult the source `.msr`.** A
`.msr` may have moved, been renamed, or never travelled with the store, so
borrowing from it makes an incomplete store look complete. Two rules keep that
honest:

- **File › Save As embeds every image series of the source `.msr`**, not only
  the DID-linked ones. It used to filter on `source_did`, which dropped 10 of 11
  series on a single-run file and 30 of 33 on a three-channel one.
- **A dataset restored from a store reports what it has**;
  `view_dataset_image_series` returns early for it rather than falling through
  to `metadata["msr_source_path"]`. That fallback is retained only for a dataset
  imported directly from a `.msr`, which legitimately has no embedded copies.

⚠ A sealed `.zarr.zip` stores its images as archive members, so their recorded
`absolute_path` does not exist on disk. `minflux_zarr.materialize_image(record)`
extracts the member once to a temp file and returns that path; every consumer
must go through it rather than testing `Path(absolute_path).is_file()`. Skipping
it is what made a package silently fall back to the `.msr` and *appear* to hold
every image.

## Remaining work

1. **Save cancellation.** Load and save now run off the UI thread
   (`_ZarrIoTask`), so neither freezes the window, but an in-flight write cannot
   be cancelled and reports stages rather than a percentage.
2. **A project-level image browser for unassigned image series.** Dataset-linked
   images reopen from the Dataset Manager and every embedded image is listed in
   one Series dropdown, but there is no view of `images/unassigned` as a set.
3. **Extraction cache lifecycle.** `materialize_image` extracts package members
   to a temp cache that is never pruned — roughly 32 MiB per opened 33-image
   package, kept until the OS clears its temp directory.
4. **The `columns_to_mfx_array` round trip.** A load builds a ~2 GiB structured
   array which `load_from_mfx_array` immediately splits back into columns; the
   columns were already in the right shape. It costs ~3 s of a 10 s load, and
   the same waste exists on the save side via `dataset_to_mfx_array`.
5. **Unconditional ZIP64.** `pack_minflux_zarr` passes `allowZip64=True`, which
   means "use ZIP64 when a limit is crossed", so a 264 MiB / 2,077-member
   package carries classic EOCD records. There is no size ceiling, but this is
   not the "ZIP64 unconditionally" the earlier plan specified — decide whether
   to force it or to let the behaviour stand as the spec.

## Application-specific formats

Deferred. The supported save set is this
application's own Zarr v2 store plus the MINFLUX table formats
(`.npy`, `.mat`, `.json`), with the generic table (`.csv`) kept as the
spreadsheet interchange path. `.msr` is read, not saved: an `.msr` file is kept
for original raw acquisitions, and the only writer is the experimental,
script-only `mfv.io.save_msr_experimental`.
