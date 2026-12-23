"""Render the existing model under scripted servo commands; no model edits.

Run from the repository root: python -B -m scripts.render_publication
Output refuses overwrite. This is a simulation illustration, not a benchmark.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

from grip.conditioning import DEFAULT_LIFT, DEFAULT_ROLL
from grip.intent import Command
from grip.teleop import SimBridge, TELEOP_PINCH


def main():
    output = Path(__file__).resolve().parents[1] / 'assets' / 'simulation.png'
    if output.exists():
        raise FileExistsError(output)
    b = SimBridge((TELEOP_PINCH, DEFAULT_LIFT, DEFAULT_ROLL))
    b.arm(0)
    for i in range(4500):
        t = i * .002
        if i % 15 == 0:
            b.submit(t, Command(True, 'Publication illustration',
                                .027 if t >= .5 else 0,
                                .027 if t >= .5 else 0,
                                .0952 if t >= 4 else 0,
                                np.pi / 3 if t >= 7 else 0), t)
        b.step(t)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0, 0, .12]
    camera.distance, camera.azimuth, camera.elevation = .48, 130, -22
    with mj.Renderer(b.model, height=480, width=640) as renderer:
        renderer.update_scene(b.data, camera)
        plt.imsave(output, renderer.render())
    print(f'Rendered {output.name}; MuJoCo warnings: {b.data.warning.number.tolist()}')


if __name__ == '__main__':
    main()
