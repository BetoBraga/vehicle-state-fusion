# Data

Two drives from the [KITTI raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php)
(Geiger, Lenz, Stiller, Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013):

| File | Drive | Duration | Samples (100 Hz) |
|---|---|---|---|
| `2011_09_30_drive_0033_oxts.csv.gz` | residential, Karlsruhe, 1.7 km | 166 s | 16,581 |
| `2011_09_30_drive_0027_oxts.csv.gz` | residential, Karlsruhe, 0.7 km, with stops | 116 s | 11,550 |

Only the OXTS GPS/INS channels of the unsynchronised `*_extract` recordings are included,
converted to one gzip CSV per drive (same 30 columns as the KITTI `dataformat.txt`, plus the
timestamp). Out-of-order packets are dropped when loading.

**License.** The KITTI data is published under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). These derived files are
redistributed under the same license, for non-commercial research and education. The code in
this repository is MIT licensed; the data is not.

To regenerate them from the original servers: `make data` (fetches only the ~2 MB of OXTS text
from each multi-GB archive using HTTP range requests).
