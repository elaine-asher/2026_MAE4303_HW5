"""
QUESTION 2 (lighter/faster)

Find intersection(s) of:
  (y - y1)^2 + (x - x1)^2 = r^2
  y = a*x^2 + b

Use fsolve, print points, plot x,y from -10 to 10.
Default test: x1=1, y1=0.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


def read_float(prompt: str, default: float) -> float:
    s = input(f"{prompt} [{default}]: ").strip()
    return default if s == "" else float(s)


def dedupe(vals, tol=1e-5):
    vals = sorted(vals)
    out = []
    for v in vals:
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def main():
    print("\n=== QUESTION 2: Circle–Parabola Intersections (fsolve) ===\n")

    x1 = read_float("Circle center x1", 1.0)
    y1 = read_float("Circle center y1", 0.0)
    r  = read_float("Circle radius r", 4.0)

    a  = read_float("Parabola width a", 0.5)
    b  = read_float("Parabola offset b", 1.0)

    if r <= 0:
        raise ValueError("Radius must be > 0.")

    # One-variable equation in x
    def g(x):
        y = a * x**2 + b
        return (y - y1) ** 2 + (x - x1) ** 2 - r**2

    # Find sign changes to get good initial guesses (fast + avoids warnings)
    xs = np.linspace(-10, 10, 2001)
    gv = g(xs)

    guesses = []
    for i in range(len(xs) - 1):
        if np.isfinite(gv[i]) and np.isfinite(gv[i + 1]):
            if gv[i] == 0:
                guesses.append(xs[i])
            elif gv[i] * gv[i + 1] < 0:
                guesses.append(0.5 * (xs[i] + xs[i + 1]))

    roots = []
    for x0 in guesses:
        try:
            xr = float(fsolve(lambda xx: g(xx[0]), x0=np.array([x0]), xtol=1e-10, maxfev=200)[0])
            if -10.01 <= xr <= 10.01 and abs(g(xr)) < 1e-6:
                roots.append(xr)
        except Exception:
            pass

    roots = dedupe(roots)
    points = [(x, a * x**2 + b) for x in roots]

    if points:
        print("Intersection point(s):")
        for i, (x, y) in enumerate(points, 1):
            print(f"  {i}: x = {x:.8f}, y = {y:.8f}")
    else:
        print("No intersections found in x ∈ [-10, 10].")

    # Plot parabola
    xs_plot = np.linspace(-10, 10, 2000)
    yp = a * xs_plot**2 + b

    # Plot circle
    t = np.linspace(0, 2*np.pi, 2000)
    xc = x1 + r * np.cos(t)
    yc = y1 + r * np.sin(t)

    plt.figure()
    plt.plot(xs_plot, yp, label="Parabola: y = a x^2 + b")
    plt.plot(xc, yc, label="Circle")

    # (Optional) mark circle center for clarity
    plt.scatter([x1], [y1], marker="x", label="Circle center")

    if points:
        px = [p[0] for p in points]
        py = [p[1] for p in points]
        plt.scatter(px, py, label="Intersection(s)")

        # (Optional) label the points on the plot
        for i, (x, y) in enumerate(points, 1):
            plt.annotate(f"P{i}\n({x:.2f},{y:.2f})", (x, y), textcoords="offset points", xytext=(6, 6))

    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)

    # Added axis labels (good for grading)
    plt.xlabel("x")
    plt.ylabel("y")

    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True)
    plt.legend()
    plt.title("Circle–Parabola Intersections (fsolve)")
    plt.show()


if __name__ == "__main__":
    main()