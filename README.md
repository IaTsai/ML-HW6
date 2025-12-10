# Machine Learning HW6 - Kernel K-means and Spectral Clustering

This project implements **Kernel K-means** and **Spectral Clustering** (Normalized Cut & Ratio Cut) for image segmentation.

## Environment Setup

### Requirements

- Python 3.8+
- NumPy
- SciPy (only `scipy.spatial.distance`)
- OpenCV
- Matplotlib
- imageio

### Installation

```bash
pip install numpy scipy opencv-python matplotlib imageio
```

Or using conda:

```bash
conda install numpy scipy opencv matplotlib imageio
```

## Project Structure

```
.
├── kernel_kmeans.py          # Kernel K-means implementation
├── spectral_clustering.py    # Spectral Clustering (Normalized & Ratio Cut)
├── image1.png                # Input image 1 (100x100)
├── image2.png                # Input image 2 (100x100)
├── kernel_kmeans/            # Kernel K-means results
│   ├── gif/                  # Clustering animation GIFs
│   └── png/                  # Final clustering results
├── spectral_clustering/      # Spectral Clustering results
│   ├── normalized_cut/
│   │   ├── gif/
│   │   ├── png/
│   │   └── eigenspace/       # Eigenspace visualizations
│   └── ratio_cut/
│       ├── gif/
│       ├── png/
│       └── eigenspace/
└── report.pdf                    # The final deliver file
```

## Methods

### Custom Kernel

The kernel combines spatial and color similarity:

$$k(x, x') = \exp(-\gamma_s \|S(x) - S(x')\|^2) \times \exp(-\gamma_c \|C(x) - C(x')\|^2)$$

where $S(x)$ is pixel coordinate and $C(x)$ is RGB color.

### Algorithms

1. **Kernel K-means**: Clustering in kernel space without explicit centroid computation
2. **Normalized Cut**: Spectral clustering using normalized Laplacian $L_{sym} = D^{-1/2}LD^{-1/2}$
3. **Ratio Cut**: Spectral clustering using unnormalized Laplacian $L = D - W$

### Initialization Methods

- Random
- K-means++
- Random Partition

## Usage

### Run Kernel K-means

```bash
cd /path/to/project
python kernel_kmeans.py
```

### Run Spectral Clustering

```bash
python spectral_clustering.py
```

### Parameters

Edit the parameters in the `__main__` section of each script:

```python
gamma_s = 0.001      # Spatial similarity parameter
gamma_c = 0.001      # Color similarity parameter
max_iter = 100       # Maximum iterations
tolerance = 10       # Convergence threshold

mode = '1'           # '0' = single test, '1' = test all combinations
n_clusters = 2       # Number of clusters (for single test)
init_method = "kmeans++"  # Initialization method
```

## Results

### Input Images

| image1          | image2          |
| --------------- | --------------- |
| ![](image1.png) | ![](image2.png) |

### Kernel K-means

| Image  | k=2                                                  | k=3                                                  | k=4                                                  |
| ------ | ---------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| image1 | ![](kernel_kmeans/png/image1_kmeans++_2clusters.png) | ![](kernel_kmeans/png/image1_kmeans++_3clusters.png) | ![](kernel_kmeans/png/image1_kmeans++_4clusters.png) |
| image2 | ![](kernel_kmeans/png/image2_kmeans++_2clusters.png) | ![](kernel_kmeans/png/image2_kmeans++_3clusters.png) | ![](kernel_kmeans/png/image2_kmeans++_4clusters.png) |

### Spectral Clustering - Normalized Cut

| Image  | k=2                                                                       | k=3                                                                       | k=4                                                                       |
| ------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| image1 | ![](spectral_clustering/normalized_cut/png/image1_kmeans++_2clusters.png) | ![](spectral_clustering/normalized_cut/png/image1_kmeans++_3clusters.png) | ![](spectral_clustering/normalized_cut/png/image1_kmeans++_4clusters.png) |
| image2 | ![](spectral_clustering/normalized_cut/png/image2_kmeans++_2clusters.png) | ![](spectral_clustering/normalized_cut/png/image2_kmeans++_3clusters.png) | ![](spectral_clustering/normalized_cut/png/image2_kmeans++_4clusters.png) |

### Spectral Clustering - Ratio Cut

| Image  | k=2                                                                  | k=3                                                                  | k=4                                                                  |
| ------ | -------------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------- |
| image1 | ![](spectral_clustering/ratio_cut/png/image1_kmeans++_2clusters.png) | ![](spectral_clustering/ratio_cut/png/image1_kmeans++_3clusters.png) | ![](spectral_clustering/ratio_cut/png/image1_kmeans++_4clusters.png) |
| image2 | ![](spectral_clustering/ratio_cut/png/image2_kmeans++_2clusters.png) | ![](spectral_clustering/ratio_cut/png/image2_kmeans++_3clusters.png) | ![](spectral_clustering/ratio_cut/png/image2_kmeans++_4clusters.png) |

### Eigenspace Visualization (k=2)

| Method         | image1                                                                    | image2                                                                    |
| -------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Normalized Cut | ![](spectral_clustering/normalized_cut/eigenspace/image1_kmeans++_2D.png) | ![](spectral_clustering/normalized_cut/eigenspace/image2_kmeans++_2D.png) |
| Ratio Cut      | ![](spectral_clustering/ratio_cut/eigenspace/image1_kmeans++_2D.png)      | ![](spectral_clustering/ratio_cut/eigenspace/image2_kmeans++_2D.png)      |

## Key Findings

1. **Spectral clustering** produces cleaner cluster boundaries than kernel K-means
2. **Normalized cut** creates more balanced clusters than ratio cut
3. **K-means++ initialization** provides more stable results but doesn't guarantee global optimum
4. **Eigenspace visualization** confirms that data points within the same cluster have similar coordinates
