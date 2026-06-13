from __future__ import annotations

from pathlib import Path

import xarray as xr


FILES = [
    Path("data/raw/osi_saf/osi_408/ice_conc_nh_polstere-100_amsr2_202205011200.nc"),
    Path("data/raw/osi_saf/osi_408a/ice_conc_nh_polstere-100_amsr2_202304251200.nc"),
]


def main() -> int:
    for path in FILES:
        print(f"FILE {path}")
        if not path.exists():
            print("  missing")
            continue
        ds = xr.open_dataset(path)
        print(f"  dims: {dict(ds.sizes)}")
        print(f"  coords: {list(ds.coords)}")
        print(f"  data_vars: {list(ds.data_vars)}")
        ice = ds["ice_conc"]
        print(f"  ice_conc dims={ice.dims} shape={ice.shape} dtype={ice.dtype} units={ice.attrs.get('units')}")
        print(f"  title: {ds.attrs.get('title')}")
        ds.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
