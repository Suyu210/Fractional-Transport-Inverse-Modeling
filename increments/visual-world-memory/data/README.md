# Moving-digit data

This directory holds locally downloaded MNIST archives. The controlled visual worlds are generated on demand; no video corpus is required.

From the visual-memory component directory:

~~~powershell
python -c "from fvm.data import ensure_mnist; ensure_mnist('data/mnist', download=True)"
~~~

The loader downloads the four standard gzip archives from the [PyTorch MNIST mirror](https://ossci-datasets.s3.amazonaws.com/mnist/) and verifies their MD5 checksums. File names, byte counts, MD5 and SHA-256 digests are recorded in [data_sources.json](../data_sources.json).

## Images become a partially observed world

Each MNIST image is resized from 28 by 28 to a 10 by 10 floating-point sprite using bilinear interpolation with antialiasing. Three independently moving sprites are composed by pixelwise maximum on a 48 by 48 periodic grid. The camera sees a 24 by 24 crop. Both object and camera displacements use integer row/column coordinates.

The task is inspired by [FloWM's MNIST World](https://flowequivariantworldmodels.github.io/). This component independently implements the generator and uses its own split sizes, horizons and evaluation protocol. The [provenance record](../data_sources.json) identifies the inspected FloWM revision and exact differences. The [FloWM license](../third_party/flowm/LICENSE) is retained with that reference.

| Split | MNIST image identities |
|---|---|
| Training | Official training images, indices 0–49,999 |
| Validation | Official training images, indices 50,000–59,999 |
| Test | Official test images, indices 0–9,999 |

Episode seeds are also disjoint across splits. The two study configurations define their own episode counts and sequence lengths. Longer occlusion samples share the same scene prefix as shorter samples. Positions, velocities, identities and known-object masks are evaluation information; the model receives only the allowed images and camera actions.

## Attribution and publication

MNIST is attributed to Yann LeCun, Corinna Cortes and Christopher J. C. Burges; the original research reference is LeCun, Bottou, Bengio and Haffner, *Gradient-based learning applied to document recognition* (1998), DOI 10.1109/5.726791.

Raw MNIST archives retain their original rights and remain separate from the code license. The exact source notice and the available license references are preserved in [data_sources.json](../data_sources.json). The reports and demonstrations contain transformed digit examples with this attribution. Original archives, generated caches and complete training artifacts are ignored by Git.

