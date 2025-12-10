"""
Machine Learning HW6 - Kernel K-means Clustering
2025 Fall

This script implements kernel k-means clustering with:
- Custom kernel (spatial + color RBF)
- Multiple initialization methods: random, k-means++, random_partition
- Visualization with GIF generation
"""

import numpy as np
from scipy.spatial.distance import squareform, pdist
import matplotlib.pyplot as plt
import imageio
import cv2
import time
import os


def custom_kernel(image, gamma_s, gamma_c):
    """
    Compute the custom kernel matrix combining spatial and color similarity.

    k(x, x') = exp(-gamma_s * ||S(x) - S(x')||^2) * exp(-gamma_c * ||C(x) - C(x')||^2)

    Args:
        image: Input image of shape (H, W, C)
        gamma_s: Hyperparameter for spatial similarity
        gamma_c: Hyperparameter for color similarity

    Returns:
        K: Kernel matrix of shape (n_points, n_points)
    """
    h, w, c = image.shape
    n_points = h * w  # For a 100x100 image, this gives us 10000 data points

    # Spatial information S(x): pixel coordinates (row, col)
    S = np.zeros((n_points, 2))
    # Color information C(x): RGB values
    C = np.zeros((n_points, c))

    # Flatten the 2D image into 1D array for easier computation
    # Each pixel becomes a data point with its (row, col) position and RGB color
    for idx in range(n_points):
        S[idx] = [idx // w, idx % w]  # Convert 1D index back to 2D coordinates
        C[idx] = image[idx // w, idx % w]

    # Compute RBF kernels using scipy.spatial.distance
    # pdist with 'sqeuclidean' computes squared Euclidean distance (saves a sqrt)
    # squareform converts the condensed distance matrix to a square matrix
    rbf_s = squareform(np.exp(-gamma_s * pdist(S, 'sqeuclidean')))
    rbf_c = squareform(np.exp(-gamma_c * pdist(C, 'sqeuclidean')))

    # Combined kernel: multiply spatial and color RBF kernels element-wise
    # High value means pixels are both spatially close AND have similar colors
    K = rbf_s * rbf_c

    # Set diagonal to 1 (a point is perfectly similar to itself)
    np.fill_diagonal(K, 1.0)

    return K


def initialization(K, n_clusters, init_method):
    """
    Initialize cluster assignments.

    Args:
        K: Kernel matrix
        n_clusters: Number of clusters
        init_method: 'random', 'kmeans++', or 'random_partition'

    Returns:
        clusters: Initial cluster assignments
    """
    n_points = K.shape[0]

    if init_method == 'random':
        # Random assignment: each point gets a random cluster label
        # Simple but can lead to very unbalanced initial clusters
        np.random.seed(42)
        clusters = np.random.randint(low=0, high=n_clusters, size=n_points)

    elif init_method == 'kmeans++':
        # K-means++ initialization adapted for kernel space
        # The idea: pick centers that are far apart from each other
        # In kernel space, we use similarity instead of distance: d = 1 - K
        np.random.seed(42)
        centers = [np.random.randint(low=0, high=n_points)]  # First center is random

        for _ in range(n_clusters - 1):
            # D(x) = min distance to any existing center
            # Since K represents similarity, we convert: distance = 1 - K
            min_distances = 1 - np.max(K[:, centers], axis=1)
            min_distances = min_distances ** 2  # Square it for D(x)^2 weighting

            # Sample next center with probability proportional to D(x)^2
            # This makes points far from existing centers more likely to be chosen
            probabilities = min_distances / min_distances.sum()
            next_center = np.random.choice(n_points, p=probabilities)
            centers.append(next_center)

        # Assign each point to its nearest center (the one with highest similarity)
        clusters = np.full(n_points, -1)
        for i in range(n_points):
            clusters[i] = np.argmax([K[i, centers[j]] for j in range(n_clusters)])

    elif init_method == 'random_partition':
        # Random partition: shuffle all points, then divide into k equal groups
        # Different from 'random': this guarantees balanced cluster sizes
        # Useful when we want to avoid empty clusters at initialization
        np.random.seed(42)
        indices = np.random.permutation(n_points)
        clusters = np.zeros(n_points, dtype=int)

        # Split shuffled indices into k roughly equal parts
        partition_size = n_points // n_clusters
        for i in range(n_clusters):
            start_idx = i * partition_size
            if i == n_clusters - 1:
                # Last partition takes all remaining points (handles non-divisible cases)
                clusters[indices[start_idx:]] = i
            else:
                clusters[indices[start_idx:start_idx + partition_size]] = i

    else:
        raise ValueError(f"Unsupported initialization method: {init_method}. "
                        "Choose 'random', 'kmeans++', or 'random_partition'.")

    return clusters


def kernel_kmeans(K, n_clusters, init_method, image_shape, max_iter=100, tolerance=10):
    """
    Kernel K-means clustering algorithm.

    In kernel space, we don't explicitly compute centroids. Instead, we use the
    kernel trick to compute distances:

    ||phi(x) - m_j||^2 = k(x,x) - (2/|C_j|) * sum_{x' in C_j} k(x,x')
                        + (1/|C_j|^2) * sum_{x',x'' in C_j} k(x',x'')

    Args:
        K: Kernel matrix
        n_clusters: Number of clusters
        init_method: Initialization method
        image_shape: Shape of original image for visualization
        max_iter: Maximum iterations
        tolerance: Convergence threshold (number of points changing clusters)

    Returns:
        clusters: Final cluster assignments
        gif_frames: List of frames for GIF visualization
    """
    n_points = K.shape[0]
    clusters = initialization(K, n_clusters, init_method)
    gif_frames = []

    # Setup colormap for visualization (using matplotlib's tab10 palette)
    colormap = plt.get_cmap("tab10", n_clusters)
    colormap = (colormap(np.arange(n_clusters))[:, :3] * 255).astype(np.uint8)

    for iter in range(max_iter):
        print(f"Iteration: {iter + 1}")
        prev_clusters = clusters.copy()

        # In kernel k-means, we can't compute centroids explicitly (they live in feature space)
        # Instead, we use the kernel trick to compute distances:
        # ||phi(x) - m_j||^2 = k(x,x) - (2/|C_j|)*sum[k(x,x')] + (1/|C_j|^2)*sum[k(x',x'')]
        #
        # term_1: k(x,x) = 1 for all points (same for everyone, so we can ignore it)
        # term_2: measures similarity of point x to cluster j
        # term_3: measures how tight/compact cluster j is

        # Precompute term_3 for each cluster (doesn't depend on x, only on cluster members)
        term_3 = np.zeros(n_clusters)
        for j in range(n_clusters):
            cluster_members = np.where(clusters == j)[0]
            if len(cluster_members) > 0:
                # Sum of all pairwise similarities within the cluster, normalized
                term_3[j] = np.sum(K[np.ix_(cluster_members, cluster_members)]) / (len(cluster_members) ** 2)

        # Update cluster assignments - assign each point to nearest cluster
        for i in range(n_points):
            distance_to_clusters = np.zeros(n_clusters)

            for j in range(n_clusters):
                cluster_members = np.where(clusters == j)[0]

                if len(cluster_members) > 0:
                    # term_2: how similar is point i to all points in cluster j
                    term_2 = -2 * np.sum(K[i, cluster_members]) / len(cluster_members)
                    distance_to_clusters[j] = term_2 + term_3[j]
                else:
                    # Empty cluster - set distance to infinity so no point gets assigned
                    distance_to_clusters[j] = np.inf

            clusters[i] = np.argmin(distance_to_clusters)

        # Create visualization frame
        cluster_result = np.zeros((n_points, 3), dtype=np.uint8)
        for i in range(n_points):
            cluster_result[i] = colormap[clusters[i]]
        cluster_result = cluster_result.reshape(image_shape)
        gif_frames.append(cluster_result)

        # Check convergence
        clusters_diff = np.sum(clusters != prev_clusters)
        print(f"Cluster changes: {clusters_diff}")

        if clusters_diff < tolerance:
            print("Converged!")
            break

    return clusters, gif_frames


def save_gif(output_path, frames, duration=0.5):
    """Save frames as GIF."""
    imageio.mimsave(output_path, frames, format='GIF', duration=duration)
    print(f".gif saved at {output_path}")


def save_last_frame_as_png(output_path, frame):
    """Save the last frame as PNG."""
    cv2.imwrite(output_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f".png saved at {output_path}")


def main(n_clusters, init_method, gamma_s, gamma_c, max_iter, tolerance, image_path):
    """
    Main function to run kernel k-means clustering.
    """
    file_name_prefix = os.path.splitext(os.path.basename(image_path))[0]
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB

    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Kernel K-means: {file_name_prefix}, {init_method}, k={n_clusters}")
    print(f"{'='*60}")

    print("Calculating custom kernel...")
    K = custom_kernel(image, gamma_s, gamma_c)

    print("Performing kernel k-means clustering...")
    clusters, gif_frames = kernel_kmeans(K, n_clusters, init_method, image.shape, max_iter, tolerance)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")

    # Save results
    output_gif_dir = "./kernel_kmeans/gif"
    output_png_dir = "./kernel_kmeans/png"
    os.makedirs(output_gif_dir, exist_ok=True)
    os.makedirs(output_png_dir, exist_ok=True)

    gif_output_path = os.path.join(output_gif_dir, f"{file_name_prefix}_{init_method}_{n_clusters}clusters.gif")
    save_gif(gif_output_path, gif_frames)

    png_output_path = os.path.join(output_png_dir, f"{file_name_prefix}_{init_method}_{n_clusters}clusters.png")
    save_last_frame_as_png(png_output_path, gif_frames[-1])

    return elapsed_time, len(gif_frames)


if __name__ == "__main__":
    # Hyperparameters
    gamma_s = 0.001  # Spatial similarity parameter
    gamma_c = 0.001  # Color similarity parameter
    max_iter = 100
    tolerance = 10

    # Test mode: 0 = single test, 1 = test all combinations
    mode = '1'

    if mode == '0':
        # Single test
        n_clusters = 2
        init_method = "kmeans++"
        image_path = "../image1.png"
        main(n_clusters, init_method, gamma_s, gamma_c, max_iter, tolerance, image_path)

    else:
        # Test all parameter combinations
        n_clusters_list = [2, 3, 4]
        init_method_list = ["random", "kmeans++", "random_partition"]
        image_path_list = ["../image1.png", "../image2.png"]

        results = []

        for image_path in image_path_list:
            for init_method in init_method_list:
                for n_clusters in n_clusters_list:
                    exec_time, iterations = main(
                        n_clusters, init_method, gamma_s, gamma_c,
                        max_iter, tolerance, image_path
                    )
                    results.append({
                        'image': os.path.basename(image_path),
                        'init': init_method,
                        'k': n_clusters,
                        'time': exec_time,
                        'iterations': iterations
                    })

        # Print summary
        print("\n" + "="*80)
        print("EXECUTION SUMMARY")
        print("="*80)
        print(f"{'Image':<12} {'Init Method':<18} {'K':<4} {'Time (s)':<12} {'Iterations':<10}")
        print("-"*80)
        for r in results:
            print(f"{r['image']:<12} {r['init']:<18} {r['k']:<4} {r['time']:<12.2f} {r['iterations']:<10}")
