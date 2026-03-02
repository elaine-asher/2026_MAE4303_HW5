"""
QUESTION 2

Using the Fsolve_demo.py file as a starting point, create a problem2.py solution
that gives the meeting point(s) of:

Circle:   (y - y1)^2 + (x - x1)^2 = r^2
Parabola: y = a*x^2 + b

Program requirements:
- Allow user to change x1, y1, radius r, parabola width a, and offset b
- Print the intersection point(s)
- Plot from -10 to 10 on both x and y axes
- Test case defaults: center at (x1=1, y1=0)
"""

# ---------------------------
# Imports
# ---------------------------
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


# ---------------------------
# Small input helper (defaults)
# ---------------------------
def read_float(prompt: str, default: float) -> float:
    s = input(f"{prompt} [{default}]: ").strip()
    return default if s == "" else float(s)


# ---------------------------
# Find intersections
# ---------------------------
def find_intersections(x1, y1, r, a, b):
    """
    Solve the system:
      (y - y1)^2 + (x - x1)^2 - r^2 = 0
      a*x^2 + b - y = 0
    Returns unique intersection points (x,y).
    """
    def equations(p):
        x, y = p
        return (
            (y - y1) ** 2 + (x - x1) ** 2 - r ** 2,
            a * x ** 2 + b - y
        )

    # Use multiple starting guesses across the plot window to find multiple roots
    guesses = []
    for gx in np.linspace(-8, 8, 9):
        gy = a * gx**2 + b
        guesses.append((gx, np.clip(gy, -8, 8)))
        guesses.append((gx, 0.0))
        guesses.append((gx, 5.0))
        guesses.append((gx, -5.0))

    sols = []
    for g in guesses:
        try:
            sol = fsolve(equations, g, xtol=1e-10, maxfev=500)
            x, y = float(sol[0]), float(sol[1])

            # keep only solutions in a reasonable range and that satisfy equations
            res1, res2 = equations((x, y))
            if abs(res1) < 1e-6 and abs(res2) < 1e-6 and -10.01 <= x <= 10.01 and -10.01 <= y <= 10.01:
                sols.append((x, y))
        except Exception:
            pass

    # Deduplicate solutions
    unique = []
    tol = 1e-5
    for x, y in sols:
        if not any(abs(x - ux) < tol and abs(y - uy) < tol for ux, uy in unique):
            unique.append((x, y))

    # Sort by x for nicer printing
    unique.sort(key=lambda p: p[0])
    return unique


# ---------------------------
# Plot
# ---------------------------
def plot_circle_parabola(x1, y1, r, a, b, points):
    xs = np.linspace(-10, 10, 2000)
    yp = a * xs**2 + b

    t = np.linspace(0, 2*np.pi, 2000)
    xc = x1 + r * np.cos(t)
    yc = y1 + r * np.sin(t)

    plt.figure()
    plt.plot(xs, yp, label="Parabola: y = a x^2 + b")
    plt.plot(xc, yc, label="Circle")

    if points:
        px = [p[0] for p in points]
        py = [p[1] for p in points]
        plt.scatter(px, py, label="Intersection(s)")

    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True)
    plt.legend()
    plt.title("Circle–Parabola Intersections (fsolve)")
    plt.show()


def main():
    print("\n=== QUESTION 2: Circle–Parabola Intersections (fsolve) ===\n")

    # Defaults match the test case center (x1=1, y1=0), radius 4
    x1 = read_float("Circle center x1", 1.0)
    y1 = read_float("Circle center y1", 0.0)
    r  = read_float("Circle radius r", 4.0)

    a  = read_float("Parabola width a", 0.5)
    b  = read_float("Parabola offset b", 1.0)

    if r <= 0:
        raise ValueError("Radius must be > 0.")

    points = find_intersections(x1, y1, r, a, b)

    if points:
        print("Intersection point(s):")
        for i, (x, y) in enumerate(points, 1):
            print(f"  {i}: x = {x:.8f}, y = {y:.8f}")
    else:
        print("No intersections found in the plotted window.")

    plot_circle_parabola(x1, y1, r, a, b, points)


if __name__ == "__main__":
    main()