import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Regenerate all 32 numbered Earth panels, 3D sphere renders, and blueprints.")
    parser.add_argument("--side", type=float, default=33.0, help="Fixed edge length in cm (default: 33.0)")
    args = parser.parse_args()

    for script in ["build_earth_model.py", "build_blueprints.py"]:
        print(f"\n=== Running {script} (--side {args.side}) ===")
        subprocess.run([sys.executable, script, "--side", str(args.side)], check=True)
    print("\nAll assets regenerated successfully!")


if __name__ == "__main__":
    main()
