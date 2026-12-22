# GIRAFE Firecube Plugin
<p align="center">
  <img src="doc/images/logo.png" alt="GIRAFE Firecube Plugin" width="125">
</p>

Ingest [GIRAFE](https://doi.org/10.5676/EUM_SAF_CM/GIRAFE/V001) netCDF products into
a zarr store using [firecube](https://eumetsat.github.io/firecube/latest/). The plugin
provides two chunk layouts optimized for timeseries (Spaghetti) and
maps (Lasagna).

## Installation

```
pip install firecube-girafe
```

## Ingestion

Save S3 storage config in `config.toml`.

```toml
[storage]
endpoint_url = "https://..."
region = "us-east-1"
access_key = "my_access_key"
secret_key = "my_secret_key"
```

Ingest using layout optimized for maps

```bash
firecube --config-file config.toml ingest girafe \
   --input-data file://${input_dir} \
   --target s3://${bucket}/girafe-maps.zarr \
   --product-name girafe \
   --write-mode staged \
   --option layout=maps \
   --option pipeline_workers=4 \
   --option pipeline_batch_size=75
```

Ingest using layout optimized for timeseries

```bash
firecube --config-file config.toml ingest girafe \
   --input-data file://${input_dir} \
   --target s3://${bucket}/girafe-timeseries.zarr \
   --product-name girafe \
   --write-mode staged \
   --option layout=timeseries \
   --option pipeline_workers=4 \
   --option pipeline_batch_size=75
```

You can also use a custom chunk layout

```bash
firecube ingest girafe \
   --input-data file:///input/girafe \
   --target file:///output/girafe-custom-layout.zarr \
   --product-name girafe \
   --write-mode direct \
   --option zarr_chunk_shape='{"time": 10, "lat": 10, "lon": 10}'
```

## Zarr Cube Usage

Define storage options

```python
storage_options = {
    "endpoint_url": "https://...",
    "key": "my_access_key",
    "secret": "my_secret_key",
    "use_ssl": True,
}
```

Compute something, for example a timeseries

```python
import xarray as xr

with xr.open_zarr(
    "s3://cm-saf-girafe-zarr/girafe-timeseries.zarr",
    group="default",
    consolidated=False,
    storage_options=storage_options,
) as ds:
    res = ds.sel(lat=0, lon=0, method="nearest").compute()
    res["precipitation"].plot()
```
