import argparse


if __name__ == "__main__":
    print("[boot] Entering main.py...", flush=True)
    print("[boot] Importing LustraApp...", flush=True)
    from lustra.app import LustraApp
    from lustra.world.terrain import ORIGIN_LAT, ORIGIN_LON

    parser = argparse.ArgumentParser(description="Run Lustra app")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose mode and show all windows")
    parser.add_argument(
        "--drone-height-m",
        type=float,
        default=45.0,
        help="Initial drone height above the ground, in meters. The trees are up to 24 m high.",
    )
    parser.add_argument(
        "--origin-lat",
        type=float,
        default=ORIGIN_LAT,
        help="Real-world latitude of the simulator's origin (default: where the map really is, south of Buca/İzmir).",
    )
    parser.add_argument(
        "--origin-lon",
        type=float,
        default=ORIGIN_LON,
        help="Real-world longitude of the simulator's origin (default: where the map really is, south of Buca/İzmir).",
    )
    parser.add_argument("--sim-host", default="127.0.0.1", help="Address of the computer running the Unreal level.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the fires.")
    parser.add_argument("--static-fires", action="store_true", help="Fires that don't spread, as in the PyBullet version.")
    parser.add_argument("--wind-speed", type=float, default=4.0, help="Wind driving the spreading fires, 10 m, m/s.")
    parser.add_argument("--wind-from", type=float, default=270.0, help="Compass direction the wind blows from.")
    parser.add_argument("--forecast-minutes", type=float, nargs="+", default=[15.0, 30.0, 60.0],
                        help="How far ahead to forecast, in minutes. Short values can be checked in a short run.")
    args = parser.parse_args()

    print("[boot] Starting app...", flush=True)
    LustraApp(
        verbose=args.verbose,
        drone_height_m=args.drone_height_m,
        origin_lat=args.origin_lat,
        origin_lon=args.origin_lon,
        sim_host=args.sim_host,
        seed=args.seed,
        spreading=not args.static_fires,
        wind_speed_ms=args.wind_speed,
        wind_from_deg=args.wind_from,
        forecast_minutes=args.forecast_minutes,
    ).run()
