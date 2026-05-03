"""
Legacy CLI version of the truss solver — preserved for reference.
The new entry point is `streamlit run app.py`.
"""
import numpy as np


def get_nodal_coordinates():
    num_nodes = int(input("Enter the total number of nodes: "))
    coords = []
    for i in range(num_nodes):
        raw = input(f"Enter coordinates for Node {i + 1} (x, y): ")
        x, y = [float(v) for v in raw.replace(',', ' ').split()]
        coords.append([x, y])
    return np.array(coords)


def get_member_connectivity():
    n = int(input("Enter the total number of members: "))
    conn = []
    for i in range(n):
        raw = input(f"Enter start and end nodes for Member {i + 1}: ")
        s, e = [int(v) for v in raw.replace(',', ' ').split()]
        conn.append([s, e])
    return np.array(conn)


def element_stiffness(E, A, L, theta):
    if L == 0:
        return np.zeros((4, 4))
    c, s = np.cos(theta), np.sin(theta)
    q = np.array([
        [c * c,  c * s, -c * c, -c * s],
        [c * s,  s * s, -c * s, -s * s],
        [-c * c, -c * s,  c * c,  c * s],
        [-c * s, -s * s,  c * s,  s * s],
    ])
    return (E * A / L) * q


def main():
    coords = get_nodal_coordinates()
    conn = get_member_connectivity()
    n_dof = 2 * coords.shape[0]
    E, A = 200e9, 0.005
    K = np.zeros((n_dof, n_dof))
    for i in range(conn.shape[0]):
        n1, n2 = conn[i] - 1
        dx, dy = coords[n2] - coords[n1]
        L = float(np.hypot(dx, dy))
        theta = float(np.arctan2(dy, dx))
        k = element_stiffness(E, A, L, theta)
        dofs = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        for r in range(4):
            for c in range(4):
                K[dofs[r], dofs[c]] += k[r, c]
    print("Assembled global K. Use the Streamlit app for full analysis.")


if __name__ == "__main__":
    main()
