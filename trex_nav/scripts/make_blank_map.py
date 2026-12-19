"""make_blank_map.py: write an all-free occupancy map for Nav2 (Project 3, step 3.0).

Why: Nav2's global costmap needs a map. trex has no lidar yet (obstacles are Project 4),
so the map is just empty floor: every pixel "free".

Format: PGM (a plain greyscale image). In map_server's 'trinary' mode, with negate: 0:
    white (254) = free, black (0) = occupied, grey (205) = unknown.

Usage (from ~/ros2_ws/src/trex_nav):
    python3 scripts/make_blank_map.py maps/blank_map.pgm
Writes: one 400 x 400 PGM = 20 m x 20 m at 0.05 m per pixel.
"""
import sys

SIZE_M = 20.0          # m, side of the square map
RESOLUTION = 0.05      # m per pixel (must match maps/blank_map.yaml)
FREE = 254             # PGM grey value read as "free"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'blank_map.pgm'
    n = int(round(SIZE_M / RESOLUTION))           # 400 pixels per side
    header = f'P5\n{n} {n}\n255\n'.encode()        # P5 = binary greyscale, max value 255
    with open(path, 'wb') as f:
        f.write(header)
        f.write(bytes([FREE]) * (n * n))
    print(f'wrote {path}: {n} x {n} px, {SIZE_M} m x {SIZE_M} m, all free')


if __name__ == '__main__':
    main()
