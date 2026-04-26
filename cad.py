import matplotlib.pyplot as plt
import numpy as np

# Define Data Points and Chord Length Parameterization
D = np.array([[0, 0], [1.5, 2], [3, 2.5], [4.5, 2], [6, 0]])

# Calculate distances between consecutive points
distances = np.linalg.norm(np.diff(D, axis=0), axis=1)
# Calculate cumulative lengths for parameterization
L = np.insert(np.cumsum(distances), 0, 0)
# Normalize to [0, 1]
t = L / L[-1]


# Order and Knot Vectors
p = 3  # Cubic B-spline (degree 3)

# Knot vector for 5 control points
u4 = np.mean(t[1:4])  # Average of t1, t2, t3
U5 = np.array([0, 0, 0, 0, u4, 1, 1, 1, 1])

# Knot vector for 4 control points
U4 = np.array([0, 0, 0, 0, 1, 1, 1, 1])


# Evaluate Basis Functions (Cox-de Boor)
def cox_de_boor(i, p, u, U):
    if p == 0:
        if U[i] <= u < U[i + 1]:
            return 1.0
        if u == U[-1] and U[i] < U[i + 1] and u == U[i + 1]:
            return 1.0
        return 0.0

    term1, term2 = 0.0, 0.0
    denom1 = U[i + p] - U[i]
    if denom1 > 0:
        term1 = ((u - U[i]) / denom1) * cox_de_boor(i, p - 1, u, U)

    denom2 = U[i + p + 1] - U[i + 1]
    if denom2 > 0:
        term2 = ((U[i + p + 1] - u) / denom2) * cox_de_boor(i + 1, p - 1, u, U)

    return term1 + term2


def build_basis_matrix(t_vals, U, num_ctrl_pts, p):
    M = np.zeros((len(t_vals), num_ctrl_pts))
    for i, u in enumerate(t_vals):
        for j in range(num_ctrl_pts):
            M[i, j] = cox_de_boor(j, p, u, U)
    return M


# Form System of Equations and Solve

# Case 1: 5 Control Points (Exact Interpolation)
M5 = build_basis_matrix(t, U5, 5, p)
P5 = np.linalg.solve(M5, D)

# Case 2: 4 Control Points (Least Squares Approximation)
M4 = build_basis_matrix(t, U4, 4, p)
P4, residuals, rank, s = np.linalg.lstsq(M4, D, rcond=None)


# Plot and Compare
def evaluate_curve(P, U, p, num_points=100):
    u_vals = np.linspace(0, 1, num_points)
    curve = np.zeros((num_points, 2))
    for i, u in enumerate(u_vals):
        for j in range(len(P)):
            curve[i] += P[j] * cox_de_boor(j, p, u, U)
    return curve


curve5 = evaluate_curve(P5, U5, p)
curve4 = evaluate_curve(P4, U4, p)

plt.figure(figsize=(10, 6))

# Plot: 5 control points setup
plt.plot(curve5[:, 0], curve5[:, 1], "b-", label="Cubic B-Spline (5 Ctrl Pts)")
plt.plot(P5[:, 0], P5[:, 1], "b--o", alpha=0.5, label="Ctrl Polygon (5 Pts)")

# Plot: 4 control points setup
plt.plot(curve4[:, 0], curve4[:, 1], "g-", label="Cubic B-Spline (4 Ctrl Pts)")
plt.plot(P4[:, 0], P4[:, 1], "g--s", alpha=0.5, label="Ctrl Polygon (4 Pts)")

# Original Data Points
plt.plot(D[:, 0], D[:, 1], "ro", markersize=8, label="Original Data Points")

plt.title("B-Spline Curve Interpolation")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.axis("equal")
plt.show()
