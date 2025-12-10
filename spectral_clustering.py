"""
Machine Learning HW6 - Spectral Clustering
2025 Fall

This script implements spectral clustering with:
- Ratio Cut (unnormalized)
- Normalized Cut
- Multiple initialization methods: random, k-means++, random_partition
- Eigenspace visualization (Part 4)
"""

import numpy as np
from scipy.spatial.distance import squareform, pdist
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
        W: Similarity (affinity) matrix of shape (n_points, n_points)
    """
    h, w, c = image.shape
    n_points = h * w

    # Spatial information S(x): pixel coordinates
    S = np.zeros((n_points, 2))
    # Color information C(x): RGB values
    C = np.zeros((n_points, c))

    for idx in range(n_points):
        S[idx] = [idx // w, idx % w]
        C[idx] = image[idx // w, idx % w]

    # Compute RBF kernels
    rbf_s = squareform(np.exp(-gamma_s * pdist(S, 'sqeuclidean')))
    rbf_c = squareform(np.exp(-gamma_c * pdist(C, 'sqeuclidean')))

    # Combined kernel
    W = rbf_s * rbf_c

    # Set diagonal to 1
    np.fill_diagonal(W, 1.0)

    return W


def eigen_decomposition(L, n_clusters):
    """
    Perform eigendecomposition on Laplacian matrix.

    Args:
        L: Laplacian matrix (unnormalized or normalized)
        n_clusters: Number of clusters (determines how many eigenvectors to use)

    Returns:
        U: Matrix of eigenvectors corresponding to smallest non-zero eigenvalues
           Shape: (n_points, n_clusters)
    """
    # np.linalg.eigh returns eigenvalues in ascending order
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Skip the first eigenvector (corresponds to eigenvalue 0)
    # Take the next k eigenvectors
    return eigenvectors[:, 1:1+n_clusters]


def initialization(data, init_method):
    """
    Initialize centroids for k-means in eigenspace.

    Args:
        data: Data points in eigenspace, shape (n_points, n_clusters)
        init_method: 'random', 'kmeans++', or 'random_partition'

    Returns:
        centroids: Initial centroids, shape (n_clusters, n_clusters)
    """
    n_points, n_clusters = data.shape

    if init_method == 'random':
        # Randomly select k points as initial centroids
        np.random.seed(42)
        indices = np.random.choice(n_points, size=n_clusters, replace=False)
        centroids = data[indices]

    elif init_method == 'kmeans++':
        # K-means++ initialization
        np.random.seed(42)
        centroids = [data[np.random.choice(n_points)]]

        for _ in range(n_clusters - 1):
            # Compute minimum squared distance to existing centroids
            min_distances = np.full(n_points, np.inf)

            for c in centroids:
                distances = np.linalg.norm(data - c, axis=1) ** 2
                min_distances = np.minimum(min_distances, distances)

            # Probability proportional to D(x)^2
            probabilities = min_distances / np.sum(min_distances)
            next_idx = np.random.choice(n_points, p=probabilities)
            centroids.append(data[next_idx])

        centroids = np.array(centroids)

    elif init_method == 'random_partition':
        # Random partition: assign points to clusters, then compute centroids
        np.random.seed(42)
        indices = np.random.permutation(n_points)
        partition_size = n_points // n_clusters

        centroids = []
        for i in range(n_clusters):
            start_idx = i * partition_size
            if i == n_clusters - 1:
                partition_indices = indices[start_idx:]
            else:
                partition_indices = indices[start_idx:start_idx + partition_size]

            # Compute centroid of this partition
            centroids.append(data[partition_indices].mean(axis=0))

        centroids = np.array(centroids)

    else:
        raise ValueError(f"Unsupported initialization method: {init_method}. "
                        "Choose 'random', 'kmeans++', or 'random_partition'.")

    return centroids


def kmeans(data, init_method, image_shape, max_iter=100, tolerance=10):
    """
    K-means clustering in eigenspace.

    Args:
        data: Data points in eigenspace, shape (n_points, k)
        init_method: Initialization method
        image_shape: Shape of original image for visualization
        max_iter: Maximum iterations
        tolerance: Convergence threshold

    Returns:
        clusters: Final cluster assignments
        gif_frames: List of frames for GIF
    """
    n_points, n_clusters = data.shape
    centroids = initialization(data, init_method)
    clusters = np.zeros(n_points, dtype=int)
    gif_frames = []

    # Setup colormap
    colormap = plt.get_cmap("tab10", n_clusters)
    colormap = (colormap(np.arange(n_clusters))[:, :3] * 255).astype(np.uint8)

    for iter in range(max_iter):
        print(f"Iteration: {iter + 1}")
        prev_clusters = clusters.copy()

        # Assign each point to nearest centroid
        distances = np.zeros((n_points, n_clusters))
        for j in range(n_clusters):
            distances[:, j] = np.linalg.norm(data - centroids[j], axis=1)

        clusters = np.argmin(distances, axis=1)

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

        # Update centroids
        new_centroids = []
        for j in range(n_clusters):
            cluster_points = data[clusters == j]
            if len(cluster_points) > 0:
                new_centroids.append(cluster_points.mean(axis=0))
            else:
                # If cluster is empty, keep old centroid
                new_centroids.append(centroids[j])
        centroids = np.array(new_centroids)

    return clusters, gif_frames


def eigenspace_visualization(data, init_method, clusters, output_dir, file_name_prefix):
    """
    Visualize clustering results in eigenspace.

    Part 4: Examine whether data points within the same cluster have
    similar coordinates in the eigenspace.

    Args:
        data: Data in eigenspace
        init_method: Initialization method (for filename)
        clusters: Cluster assignments
        output_dir: Output directory
        file_name_prefix: Prefix for output filename
    """
    n_clusters = data.shape[1]
    os.makedirs(output_dir, exist_ok=True)

    if n_clusters == 2:
        # 2D visualization
        plt.figure(figsize=(10, 8))

        for cluster_id in range(n_clusters):
            cluster_points = data[clusters == cluster_id]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                       label=f"Cluster {cluster_id}", alpha=0.6, s=10)

        plt.title("Clustering in Eigenspace (2D)")
        plt.xlabel("Eigenvector 1")
        plt.ylabel("Eigenvector 2")
        plt.legend()
        plt.grid(True, alpha=0.3)

        output_path = os.path.join(output_dir, f"{file_name_prefix}_{init_method}_2D.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"2D eigenspace visualization saved to: {output_path}")
        plt.close()

    elif n_clusters == 3:
        # 3D visualization
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        for cluster_id in range(n_clusters):
            cluster_points = data[clusters == cluster_id]
            ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                      label=f"Cluster {cluster_id}", alpha=0.6, s=10)

        ax.set_title("Clustering in Eigenspace (3D)")
        ax.set_xlabel("Eigenvector 1")
        ax.set_ylabel("Eigenvector 2")
        ax.set_zlabel("Eigenvector 3")
        ax.legend()

        output_path = os.path.join(output_dir, f"{file_name_prefix}_{init_method}_3D.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"3D eigenspace visualization saved to: {output_path}")
        plt.close()

    else:
        print(f"Eigenspace visualization only supported for k=2 or k=3, got k={n_clusters}")


def save_gif(output_path, frames, duration=0.5):
    """Save frames as GIF."""
    imageio.mimsave(output_path, frames, format='GIF', duration=duration)
    print(f".gif saved at {output_path}")


def save_last_frame_as_png(output_path, frame):
    """Save the last frame as PNG."""
    cv2.imwrite(output_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f".png saved at {output_path}")


def spectral_clustering(W, n_clusters, init_method, spectral_method, image_shape,
                        max_iter=100, tolerance=10):
    """
    Perform spectral clustering.

    Args:
        W: Similarity (affinity) matrix
        n_clusters: Number of clusters
        init_method: K-means initialization method
        spectral_method: 'ratio' for ratio cut, 'normalized' for normalized cut
        image_shape: Shape of original image
        max_iter: Maximum iterations for k-means
        tolerance: Convergence threshold

    Returns:
        clusters: Cluster assignments
        gif_frames: Visualization frames
        eigenspace_data: Data in eigenspace (for visualization)
    """
    n_points = W.shape[0]

    # Compute degree matrix
    D = np.diag(np.sum(W, axis=1))

    # Compute Laplacian matrix
    L = D - W

    if spectral_method == 'ratio':
        # Ratio Cut: Use unnormalized Laplacian L
        print("Using Ratio Cut (unnormalized Laplacian)...")
        U = eigen_decomposition(L, n_clusters)
        eigenspace_data = U

    elif spectral_method == 'normalized':
        # Normalized Cut: Use normalized Laplacian L_sym = D^(-1/2) L D^(-1/2)
        print("Using Normalized Cut (normalized Laplacian)...")

        # Compute D^(-1/2)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
        L_sym = D_inv_sqrt @ L @ D_inv_sqrt

        U = eigen_decomposition(L_sym, n_clusters)

        # Normalize rows to unit length
        row_norms = np.linalg.norm(U, axis=1, keepdims=True)
        # Avoid division by zero
        row_norms = np.where(row_norms == 0, 1, row_norms)
        T = U / row_norms
        eigenspace_data = T

    else:
        raise ValueError(f"Unsupported spectral method: {spectral_method}. "
                        "Choose 'ratio' or 'normalized'.")

    # Perform k-means clustering in eigenspace
    clusters, gif_frames = kmeans(eigenspace_data, init_method, image_shape,
                                  max_iter, tolerance)

    return clusters, gif_frames, eigenspace_data


def main(n_clusters, init_method, spectral_method, gamma_s, gamma_c,
         max_iter, tolerance, image_path):
    """
    Main function to run spectral clustering.
    """
    file_name_prefix = os.path.splitext(os.path.basename(image_path))[0]
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Spectral Clustering ({spectral_method} cut): {file_name_prefix}, {init_method}, k={n_clusters}")
    print(f"{'='*60}")

    print("Calculating similarity matrix...")
    W = custom_kernel(image, gamma_s, gamma_c)

    print("Performing spectral clustering...")
    clusters, gif_frames, eigenspace_data = spectral_clustering(
        W, n_clusters, init_method, spectral_method, image.shape,
        max_iter, tolerance
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")

    # Save results
    output_gif_dir = f"./spectral_clustering/{spectral_method}_cut/gif"
    output_png_dir = f"./spectral_clustering/{spectral_method}_cut/png"
    os.makedirs(output_gif_dir, exist_ok=True)
    os.makedirs(output_png_dir, exist_ok=True)

    gif_output_path = os.path.join(output_gif_dir,
                                   f"{file_name_prefix}_{init_method}_{n_clusters}clusters.gif")
    save_gif(gif_output_path, gif_frames)

    png_output_path = os.path.join(output_png_dir,
                                   f"{file_name_prefix}_{init_method}_{n_clusters}clusters.png")
    save_last_frame_as_png(png_output_path, gif_frames[-1])

    # Part 4: Eigenspace visualization (only for k=2 or k=3)
    if n_clusters in [2, 3]:
        eigenspace_dir = f"./spectral_clustering/{spectral_method}_cut/eigenspace"
        eigenspace_visualization(eigenspace_data, init_method, clusters,
                                eigenspace_dir, file_name_prefix)

    return elapsed_time, len(gif_frames)


if __name__ == "__main__":
    # Hyperparameters
    gamma_s = 0.001
    gamma_c = 0.001
    max_iter = 100
    tolerance = 10

    # Test mode
    mode = '1'  # 0 = single test, 1 = test all combinations

    if mode == '0':
        # Single test
        n_clusters = 2
        init_method = "kmeans++"
        spectral_method = "normalized"
        image_path = "../image1.png"
        main(n_clusters, init_method, spectral_method, gamma_s, gamma_c,
             max_iter, tolerance, image_path)

    else:
        # Test all combinations
        n_clusters_list = [2, 3, 4]
        init_method_list = ["random", "kmeans++", "random_partition"]
        spectral_method_list = ["normalized", "ratio"]
        image_path_list = ["../image1.png", "../image2.png"]

        results = []

        for spectral_method in spectral_method_list:
            for image_path in image_path_list:
                for init_method in init_method_list:
                    for n_clusters in n_clusters_list:
                        exec_time, iterations = main(
                            n_clusters, init_method, spectral_method,
                            gamma_s, gamma_c, max_iter, tolerance, image_path
                        )
                        results.append({
                            'method': spectral_method,
                            'image': os.path.basename(image_path),
                            'init': init_method,
                            'k': n_clusters,
                            'time': exec_time,
                            'iterations': iterations
                        })

        # Print summary
        print("\n" + "="*100)
        print("EXECUTION SUMMARY")
        print("="*100)
        print(f"{'Method':<12} {'Image':<12} {'Init':<18} {'K':<4} {'Time (s)':<12} {'Iterations':<10}")
        print("-"*100)
        for r in results:
            print(f"{r['method']:<12} {r['image']:<12} {r['init']:<18} {r['k']:<4} {r['time']:<12.2f} {r['iterations']:<10}")
